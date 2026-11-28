#include "Wrinkles.h"

#include "Globals.h"
#include "Utils/D3D.h"

#include <chrono>
#include <cmath>

namespace SkinWrinkles
{
	namespace
	{
		// The morphs are far coarser than this: a 12,000-vertex head has about two texels between vertices.
		constexpr uint32_t MapSize = 256;
		constexpr uint32_t MipLevels = 5;
		constexpr uint32_t MaxElements = 1u << 20;
		constexpr size_t MaxFileBytes = 256ull << 20;
		// Normal-change slices first, then one compression slice per crease layer.
		constexpr uint32_t SliceCount = LayerCount + CreaseLayerCount;
		constexpr uint32_t Channels = SliceCount * 3;
		constexpr uint32_t CreaseChannel = LayerCount * 3;

		struct V3
		{
			float x = 0, y = 0, z = 0;
			V3 operator+(const V3& o) const { return { x + o.x, y + o.y, z + o.z }; }
			V3 operator-(const V3& o) const { return { x - o.x, y - o.y, z - o.z }; }
			V3 operator*(float s) const { return { x * s, y * s, z * s }; }
		};
		V3 Cross(const V3& a, const V3& b) { return { a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x }; }
		V3 Normalized(const V3& a)
		{
			const float length = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
			return length > 1e-20f && std::isfinite(length) ? a * (1.0f / length) : V3{};
		}

		struct Reader
		{
			std::span<const uint8_t> bytes;
			size_t offset = 0;

			const uint8_t* Take(size_t a_count)
			{
				if (a_count > bytes.size() - offset)
					throw std::runtime_error("file is truncated");
				const auto* start = bytes.data() + offset;
				offset += a_count;
				return start;
			}
			template <class T>
			T Read()
			{
				T value;
				std::memcpy(&value, Take(sizeof(T)), sizeof(T));
				return value;
			}
			uint32_t Count()
			{
				const auto value = Read<int32_t>();
				if (value < 0 || static_cast<uint32_t>(value) > MaxElements)
					throw std::runtime_error("count out of range");
				return static_cast<uint32_t>(value);
			}
		};

		struct Morph
		{
			std::string name;
			float scale = 0;
			const uint8_t* deltas = nullptr;  ///< Three int16 per vertex, unaligned.
		};
		using Face = std::array<uint32_t, 3>;
		struct TriFile
		{
			std::vector<V3> positions;
			std::vector<std::array<float, 2>> uvs;
			std::vector<Face> faces, uvFaces;
			std::vector<Morph> morphs;
		};

		// FaceGen TRI ("FRTRI003"): header, positions, faces, UVs, UV faces, then named morphs of int16 offsets.
		TriFile Parse(std::span<const uint8_t> a_bytes)
		{
			Reader reader{ a_bytes };
			if (std::memcmp(reader.Take(8), "FRTRI003", 8) != 0)
				throw std::runtime_error("not a FRTRI003 file");
			const uint32_t vertexCount = reader.Count();
			const uint32_t triangleCount = reader.Count();
			const uint32_t quadCount = reader.Count();
			reader.Take(8);
			const uint32_t uvCount = reader.Count();
			reader.Take(4);
			const uint32_t morphCount = reader.Count();
			reader.Count();
			const uint32_t modifierVertexCount = reader.Count();
			reader.Take(16);
			if (vertexCount == 0 || triangleCount + quadCount == 0 || uvCount == 0)
				throw std::runtime_error("file has no mesh");

			TriFile file;
			file.positions.resize(vertexCount);
			std::memcpy(file.positions.data(), reader.Take(size_t(vertexCount) * 12), size_t(vertexCount) * 12);
			reader.Take(size_t(modifierVertexCount) * 12);
			const auto readFaces = [&](std::vector<Face>& a_faces, uint32_t a_limit) {
				a_faces.reserve(size_t(triangleCount) + size_t(quadCount) * 2);
				const auto index = [&] {
					const auto value = reader.Read<int32_t>();
					if (value < 0 || static_cast<uint32_t>(value) >= a_limit)
						throw std::runtime_error("face index out of range");
					return static_cast<uint32_t>(value);
				};
				for (uint32_t i = 0; i < triangleCount; ++i) {
					const uint32_t a = index(), b = index(), c = index();
					a_faces.push_back({ a, b, c });
				}
				for (uint32_t i = 0; i < quadCount; ++i) {
					const uint32_t a = index(), b = index(), c = index(), d = index();
					a_faces.push_back({ a, b, c });
					a_faces.push_back({ a, c, d });
				}
			};
			readFaces(file.faces, vertexCount);
			file.uvs.resize(uvCount);
			std::memcpy(file.uvs.data(), reader.Take(size_t(uvCount) * 8), size_t(uvCount) * 8);
			readFaces(file.uvFaces, uvCount);
			for (uint32_t i = 0; i < morphCount; ++i) {
				Morph morph;
				const uint32_t length = reader.Count();
				const auto* text = reinterpret_cast<const char*>(reader.Take(length));
				morph.name.assign(text, strnlen(text, length));
				morph.scale = reader.Read<float>();
				morph.deltas = reader.Take(size_t(vertexCount) * 6);
				if (std::isfinite(morph.scale))
					file.morphs.push_back(std::move(morph));
			}
			return file;
		}

		/// Morphs summed into one layer; the first alternative whose morphs all exist is used.
		struct Recipe
		{
			float scale = 0;
			std::array<std::string_view, 4> morphs{};
		};
		constexpr std::array<std::array<Recipe, 3>, LayerCount> Recipes{ {
			{ { { 1.0f, { "BrowUpLeft" } } } },
			{ { { 1.0f, { "BrowUpRight" } } } },
			{ { { 0.6f, { "BrowDownLeft", "BrowInLeft" } }, { 1.0f, { "BrowDownLeft" } } } },
			{ { { 0.6f, { "BrowDownRight", "BrowInRight" } }, { 1.0f, { "BrowDownRight" } } } },
			{ { { 1.0f, { "SquintLeft" } } } },
			{ { { 1.0f, { "SquintRight" } } } },
			{ { { 1.0f, { "BlinkLeft" } } } },
			{ { { 1.0f, { "BlinkRight" } } } },
			{ { { 1.0f, { "MoodHappy" } }, { 1.0f, { "DialogueHappy" } } } },
			{ { { 1.0f, { "MoodDisgusted" } }, { 1.0f, { "DialogueDisgusted" } }, { 1.0f, { "MoodAnger" } } } },
			{ { { 1.0f, { "CombatShout" } }, { 1.0f, { "BigAah" } } } },
			{ { { 1.0f, { "MoodSad" } }, { 1.0f, { "DialogueSad" } } } },
			// Lip sync, in the engine's phoneme order.
			{ { { 1.0f, { "Aah" } } } },
			{ { { 1.0f, { "BigAah" } } } },
			{ { { 1.0f, { "BMP" } } } },
			{ { { 1.0f, { "ChJSh" } } } },
			{ { { 1.0f, { "DST" } } } },
			{ { { 1.0f, { "Eee" } } } },
			{ { { 1.0f, { "Eh" } } } },
			{ { { 1.0f, { "FV" } } } },
			{ { { 1.0f, { "I" } } } },
			{ { { 1.0f, { "K" } } } },
			{ { { 1.0f, { "N" } } } },
			{ { { 1.0f, { "Oh" } } } },
			{ { { 1.0f, { "OohQ" } } } },
			{ { { 1.0f, { "R" } } } },
			{ { { 1.0f, { "Th" } } } },
			{ { { 1.0f, { "W" } } } },
		} };

		const Morph* FindMorph(const TriFile& a_file, std::string_view a_name)
		{
			for (const auto& morph : a_file.morphs)
				if (morph.name.size() == a_name.size() && _strnicmp(morph.name.data(), a_name.data(), a_name.size()) == 0)
					return &morph;
			return nullptr;
		}

		/// Where and along which UV axis a morph compresses the skin, averaged onto the UV vertices of one layer.
		/// Stored as the compression (doubled, so 50% fills the range) times the doubled angle of its axis,
		/// which lets opposite directions along one axis add up instead of cancelling. z holds the change in
		/// surface area, doubled likewise: negative where skin bunches up, positive where it is pulled thin.
		void Compression(const TriFile& a_file, const std::vector<V3>& a_moved, uint32_t a_layer, std::vector<V3>& a_creases)
		{
			const auto dot = [](const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; };
			std::vector<float> weights(a_file.uvs.size());
			for (size_t f = 0; f < a_file.faces.size(); ++f) {
				const auto& face = a_file.faces[f];
				const auto& uvFace = a_file.uvFaces[f];
				const float u1 = a_file.uvs[uvFace[1]][0] - a_file.uvs[uvFace[0]][0], v1 = a_file.uvs[uvFace[1]][1] - a_file.uvs[uvFace[0]][1];
				const float u2 = a_file.uvs[uvFace[2]][0] - a_file.uvs[uvFace[0]][0], v2 = a_file.uvs[uvFace[2]][1] - a_file.uvs[uvFace[0]][1];
				const float determinant = u1 * v2 - v1 * u2;
				if (!(std::abs(determinant) > 1e-12f))
					continue;
				// Metric of the surface in UV coordinates, before and after the morph.
				const auto metric = [&](const std::vector<V3>& a_positions, float& a_uu, float& a_uv, float& a_vv, float& a_area) {
					const V3 e1 = a_positions[face[1]] - a_positions[face[0]], e2 = a_positions[face[2]] - a_positions[face[0]];
					const V3 alongU = (e1 * v2 - e2 * v1) * (1.0f / determinant);
					const V3 alongV = (e2 * u1 - e1 * u2) * (1.0f / determinant);
					a_uu = dot(alongU, alongU);
					a_uv = dot(alongU, alongV);
					a_vv = dot(alongV, alongV);
					const V3 normal = Cross(e1, e2);
					a_area = std::sqrt(dot(normal, normal));
				};
				float a, b, c, area, ma, mb, mc, movedArea;
				metric(a_file.positions, a, b, c, area);
				metric(a_moved, ma, mb, mc, movedArea);
				const float baseDeterminant = a * c - b * b;
				if (!(baseDeterminant > 1e-20f) || !(area > 0))
					continue;
				// Squared stretch along each UV direction: eigenvalues of inverse(base metric) * moved metric.
				const float m00 = (c * ma - b * mb) / baseDeterminant, m01 = (c * mb - b * mc) / baseDeterminant;
				const float m10 = (a * mb - b * ma) / baseDeterminant, m11 = (a * mc - b * mb) / baseDeterminant;
				const float mean = 0.5f * (m00 + m11);
				const float smallest = mean - std::sqrt(std::max(0.0f, mean * mean - (m00 * m11 - m01 * m10)));
				if (!std::isfinite(smallest))
					continue;
				const float compression = std::clamp(1.0f - std::sqrt(std::max(smallest, 0.0f)), 0.0f, 0.5f) * 2.0f;
				float dx = m01, dy = smallest - m00;
				if (dx * dx + dy * dy < 1e-12f) {
					dx = smallest - m11;
					dy = m10;
				}
				const float length = std::sqrt(dx * dx + dy * dy);
				V3 value{};
				if (length > 1e-6f) {
					dx /= length;
					dy /= length;
					value = V3{ dx * dx - dy * dy, 2.0f * dx * dy, 0.0f } * compression;
				}
				if (const float areaChange = std::sqrt(std::max(m00 * m11 - m01 * m10, 0.0f)) - 1.0f; std::isfinite(areaChange))
					value.z = std::clamp(areaChange, -0.5f, 0.5f) * 2.0f;
				for (const auto corner : uvFace) {
					auto& sum = a_creases[size_t(corner) * CreaseLayerCount + a_layer];
					sum = sum + value * area;
					weights[corner] += area;
				}
			}
			for (size_t i = 0; i < weights.size(); ++i)
				if (weights[i] > 0) {
					auto& sum = a_creases[i * CreaseLayerCount + a_layer];
					sum = sum * (1.0f / weights[i]);
				}
		}

		/// Per-vertex normal change of each layer, `LayerCount` values per vertex, and per-UV-vertex compression
		/// of the crease layers, `CreaseLayerCount` values per UV vertex.
		std::vector<V3> NormalDeltas(const TriFile& a_file, uint32_t& a_missingLayers, std::vector<V3>& a_creases)
		{
			a_creases.assign(a_file.uvs.size() * CreaseLayerCount, {});
			const size_t vertexCount = a_file.positions.size();

			// Vertices split along UV seams share a position; they must share a normal or the seam shows.
			std::vector<uint32_t> shared(vertexCount);
			{
				struct Key
				{
					uint32_t x, y, z;
					bool operator==(const Key&) const = default;
				};
				struct Hash
				{
					size_t operator()(const Key& k) const { return (size_t(k.x) * 73856093u) ^ (size_t(k.y) * 19349663u) ^ (size_t(k.z) * 83492791u); }
				};
				std::unordered_map<Key, uint32_t, Hash> first;
				first.reserve(vertexCount);
				for (uint32_t i = 0; i < vertexCount; ++i) {
					Key key;
					std::memcpy(&key, &a_file.positions[i], sizeof(key));
					shared[i] = first.try_emplace(key, i).first->second;
				}
			}
			const auto normals = [&](const std::vector<V3>& a_positions) {
				std::vector<V3> sums(vertexCount);
				for (const auto& face : a_file.faces) {
					const V3 normal = Cross(a_positions[face[1]] - a_positions[face[0]], a_positions[face[2]] - a_positions[face[0]]);
					for (const auto corner : face)
						sums[shared[corner]] = sums[shared[corner]] + normal;
				}
				for (auto& sum : sums)
					sum = Normalized(sum);
				return sums;
			};
			const auto base = normals(a_file.positions);

			std::vector<V3> deltas(vertexCount * LayerCount);
			std::vector<V3> moved;
			for (uint32_t layer = 0; layer < LayerCount; ++layer) {
				const Recipe* chosen = nullptr;
				for (const auto& recipe : Recipes[layer]) {
					if (recipe.scale == 0)
						continue;
					bool complete = true;
					for (const auto name : recipe.morphs)
						complete = complete && (name.empty() || FindMorph(a_file, name));
					if (complete) {
						chosen = &recipe;
						break;
					}
				}
				if (!chosen) {
					++a_missingLayers;
					continue;
				}
				moved = a_file.positions;
				for (const auto name : chosen->morphs) {
					if (name.empty())
						continue;
					const auto* morph = FindMorph(a_file, name);
					const float scale = morph->scale * chosen->scale;
					for (size_t i = 0; i < vertexCount; ++i) {
						int16_t offset[3];
						std::memcpy(offset, morph->deltas + i * 6, sizeof(offset));
						moved[i] = moved[i] + V3{ float(offset[0]), float(offset[1]), float(offset[2]) } * scale;
					}
				}
				if (layer < CreaseLayerCount)
					Compression(a_file, moved, layer, a_creases);
				const auto changed = normals(moved);
				for (size_t i = 0; i < vertexCount; ++i)
					deltas[i * LayerCount + layer] = changed[shared[i]] - base[shared[i]];
			}
			return deltas;
		}

		/// Draws the per-vertex values into the UV layout, then pads the island borders outwards.
		std::vector<float> Rasterize(const TriFile& a_file, const std::vector<V3>& a_deltas, const std::vector<V3>& a_creases)
		{
			constexpr int size = int(MapSize);
			std::vector<float> texels(size_t(size) * size * Channels);
			std::vector<uint8_t> covered(size_t(size) * size);
			for (size_t f = 0; f < a_file.faces.size(); ++f) {
				const auto& face = a_file.faces[f];
				const auto& uvFace = a_file.uvFaces[f];
				float px[3], py[3];
				bool finite = true;
				for (int i = 0; i < 3; ++i) {
					px[i] = a_file.uvs[uvFace[i]][0] * size - 0.5f;
					py[i] = a_file.uvs[uvFace[i]][1] * size - 0.5f;
					finite = finite && std::isfinite(px[i]) && std::isfinite(py[i]);
				}
				if (!finite)
					continue;
				const float area = (px[1] - px[0]) * (py[2] - py[0]) - (px[2] - px[0]) * (py[1] - py[0]);
				if (std::abs(area) < 1e-9f)
					continue;
				const int x0 = std::max(0, int(std::floor(std::min({ px[0], px[1], px[2] }))));
				const int x1 = std::min(size - 1, int(std::ceil(std::max({ px[0], px[1], px[2] }))));
				const int y0 = std::max(0, int(std::floor(std::min({ py[0], py[1], py[2] }))));
				const int y1 = std::min(size - 1, int(std::ceil(std::max({ py[0], py[1], py[2] }))));
				for (int y = y0; y <= y1; ++y) {
					for (int x = x0; x <= x1; ++x) {
						const float w0 = ((px[1] - x) * (py[2] - y) - (px[2] - x) * (py[1] - y)) / area;
						const float w1 = ((px[2] - x) * (py[0] - y) - (px[0] - x) * (py[2] - y)) / area;
						const float w2 = 1.0f - w0 - w1;
						if (w0 < -1e-3f || w1 < -1e-3f || w2 < -1e-3f)
							continue;
						const size_t pixel = size_t(y) * size + x;
						covered[pixel] = 1;
						float* out = texels.data() + pixel * Channels;
						for (uint32_t layer = 0; layer < LayerCount; ++layer) {
							const V3 value = a_deltas[face[0] * LayerCount + layer] * w0 + a_deltas[face[1] * LayerCount + layer] * w1 +
							                 a_deltas[face[2] * LayerCount + layer] * w2;
							out[layer * 3] = value.x;
							out[layer * 3 + 1] = value.y;
							out[layer * 3 + 2] = value.z;
						}
						for (uint32_t layer = 0; layer < CreaseLayerCount; ++layer) {
							const V3 value = a_creases[uvFace[0] * CreaseLayerCount + layer] * w0 + a_creases[uvFace[1] * CreaseLayerCount + layer] * w1 +
							                 a_creases[uvFace[2] * CreaseLayerCount + layer] * w2;
							out[CreaseChannel + layer * 3] = value.x;
							out[CreaseChannel + layer * 3 + 1] = value.y;
						}
					}
				}
			}

			// Filtering and the lower mips read past island borders.
			for (int pass = 0; pass < 8; ++pass) {
				const auto before = covered;
				for (int y = 0; y < size; ++y) {
					for (int x = 0; x < size; ++x) {
						const size_t pixel = size_t(y) * size + x;
						if (before[pixel])
							continue;
						float sum[Channels]{};
						int count = 0;
						constexpr int steps[4][2]{ { 1, 0 }, { -1, 0 }, { 0, 1 }, { 0, -1 } };
						for (const auto& step : steps) {
							const int nx = x + step[0], ny = y + step[1];
							if (nx < 0 || ny < 0 || nx >= size || ny >= size || !before[size_t(ny) * size + nx])
								continue;
							const float* source = texels.data() + (size_t(ny) * size + nx) * Channels;
							for (uint32_t c = 0; c < Channels; ++c)
								sum[c] += source[c];
							++count;
						}
						if (!count)
							continue;
						float* out = texels.data() + pixel * Channels;
						for (uint32_t c = 0; c < Channels; ++c)
							out[c] = sum[c] / count;
						covered[pixel] = 1;
					}
				}
			}
			return texels;
		}

		winrt::com_ptr<ID3D11ShaderResourceView> Upload(std::vector<float> a_texels, const std::string& a_path)
		{
			// R10G10B10A2: -1..1 per channel around 512, so no change decodes to exactly zero.
			const auto encode = [](float a_value) {
				return uint32_t(std::clamp(std::lround(a_value * 511.0f) + 512l, 0l, 1023l));
			};
			std::vector<std::vector<uint32_t>> images(size_t(SliceCount) * MipLevels);
			std::vector<D3D11_SUBRESOURCE_DATA> initial(images.size());
			uint32_t size = MapSize;
			for (uint32_t mip = 0; mip < MipLevels; ++mip) {
				for (uint32_t layer = 0; layer < SliceCount; ++layer) {
					auto& image = images[size_t(layer) * MipLevels + mip];
					image.resize(size_t(size) * size);
					for (size_t pixel = 0; pixel < image.size(); ++pixel) {
						const float* value = a_texels.data() + pixel * Channels + layer * 3;
						image[pixel] = encode(value[0]) | (encode(value[1]) << 10) | (encode(value[2]) << 20) | (3u << 30);
					}
					initial[size_t(layer) * MipLevels + mip] = { image.data(), size * 4, 0 };
				}
				if (mip + 1 == MipLevels)
					break;
				const uint32_t half = size / 2;
				std::vector<float> smaller(size_t(half) * half * Channels);
				for (uint32_t y = 0; y < half; ++y)
					for (uint32_t x = 0; x < half; ++x)
						for (uint32_t c = 0; c < Channels; ++c) {
							const auto at = [&](uint32_t a_x, uint32_t a_y) { return a_texels[(size_t(a_y) * size + a_x) * Channels + c]; };
							smaller[(size_t(y) * half + x) * Channels + c] =
								0.25f * (at(x * 2, y * 2) + at(x * 2 + 1, y * 2) + at(x * 2, y * 2 + 1) + at(x * 2 + 1, y * 2 + 1));
						}
				a_texels = std::move(smaller);
				size = half;
			}

			D3D11_TEXTURE2D_DESC desc{};
			desc.Width = desc.Height = MapSize;
			desc.MipLevels = MipLevels;
			desc.ArraySize = SliceCount;
			desc.Format = DXGI_FORMAT_R10G10B10A2_UNORM;
			desc.SampleDesc.Count = 1;
			desc.Usage = D3D11_USAGE_IMMUTABLE;
			desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
			winrt::com_ptr<ID3D11Texture2D> texture;
			DX::ThrowIfFailed(globals::d3d::device->CreateTexture2D(&desc, initial.data(), texture.put()));
			Util::SetResourceName(texture.get(), "Skin::Wrinkles %s", a_path.c_str());
			winrt::com_ptr<ID3D11ShaderResourceView> view;
			DX::ThrowIfFailed(globals::d3d::device->CreateShaderResourceView(texture.get(), nullptr, view.put()));
			Util::SetResourceName(view.get(), "Skin::Wrinkles %s SRV", a_path.c_str());
			return view;
		}

		void Bake(Entry& a_entry)
		{
			const auto start = std::chrono::steady_clock::now();
			try {
				RE::BSResourceNiBinaryStream input(a_entry.path);
				if (!input.good() || !input.stream)
					throw std::runtime_error("file not found");
				const size_t size = input.stream->totalSize;
				if (size > MaxFileBytes)
					throw std::runtime_error("file is too large");
				std::vector<uint8_t> bytes(size);
				if (!input.read(reinterpret_cast<char*>(bytes.data()), static_cast<uint32_t>(bytes.size())))
					throw std::runtime_error("file could not be read");
				const auto file = Parse(bytes);
				std::vector<V3> creases;
				const auto deltas = NormalDeltas(file, a_entry.missingLayers, creases);
				if (a_entry.missingLayers == LayerCount)
					throw std::runtime_error("file has no expression morphs");
				a_entry.view = Upload(Rasterize(file, deltas, creases), a_entry.path);
				a_entry.vertexCount = static_cast<uint32_t>(file.positions.size());
				a_entry.valid = true;
				const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
				logger::info("[Advanced Skin] Wrinkle map baked from {} in {} ms ({} vertices, {} of {} layers)", a_entry.path, elapsed,
					a_entry.vertexCount, LayerCount - a_entry.missingLayers, LayerCount);
			} catch (const std::exception& e) {
				a_entry.view = nullptr;
				a_entry.valid = false;
				logger::warn("[Advanced Skin] No wrinkle map for {}: {}", a_entry.path, e.what());
			}
			a_entry.done = true;
		}

		std::mutex cacheMutex;
		std::unordered_map<std::string, std::shared_ptr<Entry>> cache;

		/// Lowercase, backslashed and under meshes\, as BSResourceNiBinaryStream expects.
		std::string ResourcePath(const char* a_model)
		{
			std::string path = a_model ? a_model : "";
			for (auto& character : path)
				character = character == '/' ? '\\' : static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
			while (!path.empty() && path.front() == '\\')
				path.erase(path.begin());
			if (path.empty())
				return path;
			if (path.starts_with("data\\"))
				path.erase(0, 5);
			return path.starts_with("meshes\\") ? path : "meshes\\" + path;
		}
	}

	std::shared_ptr<Entry> Request(RE::Actor* a_actor)
	{
		auto* npc = a_actor ? a_actor->GetActorBase() : nullptr;
		auto* headPart = npc ? npc->GetCurrentHeadPartByType(RE::BGSHeadPart::HeadPartType::kFace) : nullptr;
		if (!headPart)
			return {};
		auto path = ResourcePath(headPart->morphs[RE::BGSHeadPart::MorphIndices::kDefaultMorph].GetModel());
		if (path.empty())
			return {};

		std::lock_guard lock(cacheMutex);
		auto& entry = cache[path];
		if (!entry) {
			entry = std::make_shared<Entry>();
			entry->path = std::move(path);
			// The entry outlives its job: the future is its last member and joins first.
			entry->job = std::async(std::launch::async, [target = entry.get()] { Bake(*target); });
		}
		return entry;
	}

	std::vector<std::shared_ptr<Entry>> Entries()
	{
		std::lock_guard lock(cacheMutex);
		std::vector<std::shared_ptr<Entry>> result;
		result.reserve(cache.size());
		for (const auto& [path, entry] : cache)
			result.push_back(entry);
		return result;
	}
}
