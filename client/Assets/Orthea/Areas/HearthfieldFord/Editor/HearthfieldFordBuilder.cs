using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;

namespace Orthea.Areas.Editor
{
    /// <summary>
    /// Builds the Hearthfield Ford showcase scene from the files exported by
    /// art/hearthfield-ford/export_unity.py (meshes, textures and hearthfield_ford.json).
    ///
    /// The scene is built automatically the first time the project is opened, and again from
    /// the menu: Orthea > Build Hearthfield Ford scene. When newer models or textures arrive
    /// (the stamp in hearthfield_ford.json changes), the builder offers to rebuild the scene.
    /// </summary>
    [InitializeOnLoad]
    public static class HearthfieldFordBuilder
    {
        private const string Root = "Assets/Orthea/Areas/HearthfieldFord";
        private const string ScenePath = Root + "/HearthfieldFord.unity";
        internal const string LayoutPath = Root + "/hearthfield_ford.json";
        // Unnamed user layers for the things that some lamp leaves alone or lights alone (the lantern's own iron
        // and glass, which its lamp leaves alone): Unity sorts what a light reaches by layer. Layer 9 is
        // CrestRiver's.
        private static readonly int[] LinkLayers = { 8, 10, 11, 12 };
        // The sky as the camera sees it, and the dimmer sky that only mirrors see (the reflection probe's view).
        // Two more unnamed user layers.
        internal const int SkyLayer = 13;
        internal const int MirrorLayer = 14;
        // The capsules round the trees' trunks: the player walks into them, the follow camera's SphereCast leaves
        // them out (AreaShowcase.cameraBlockers), so the camera does not jump in front of every trunk it passes.
        // One more unnamed user layer; nothing is drawn on it.
        internal const int TrunkLayer = 15;
        private const string MaterialsDir = Root + "/Materials";
        private const string TexturesDir = Root + "/Textures";
        private const string MeshesDir = Root + "/Meshes";
        private const string AutoBuildKey = "Orthea.HearthfieldFord.AutoBuilt";
        // the stamp of the export the scene was built from: a plain file in the project's UserSettings folder
        // (not in git), because it is on disk at once and so survives Unity closing badly
        private const string BuiltFromFile = "UserSettings/Orthea.HearthfieldFord.BuiltFrom.txt";
        // the stamp this Unity session has already asked about, so the question comes once
        private const string AskedKey = "Orthea.HearthfieldFord.AskedAbout";
        // raise this when a change to the builder itself should rebuild scenes that were built before it
        private const string BuilderVersion = "17";
        // alpha materials that are blended rather than cut out: their pictures are partly see-through all over
        private static readonly HashSet<string> SoftAlpha = new HashSet<string> { "StoneFrost" };
        private const string TileShaderName = "Orthea/TileVariants";
        internal const string TileShaderPath = Root + "/Shaders/TileVariants.shader";

        private static int _autoBuildTries;
        // textures, meshes and shaders that Unity could not hand over during the build that is running
        private static int _missing;

        static HearthfieldFordBuilder()
        {
            EditorApplication.delayCall += AutoBuildOnce;
            // files that arrived while the game was playing are asked about when Play stops
            EditorApplication.playModeStateChanged += state =>
            {
                if (state == PlayModeStateChange.EnteredEditMode) EditorApplication.delayCall += LayoutChanged;
            };
        }

        /// <summary>Called when hearthfield_ford.json changes while Unity is open.</summary>
        internal static void LayoutChanged()
        {
            _autoBuildTries = 0;
            AutoBuildOnce();
        }

        /// <summary>
        /// The stamp of the exported files, together with this builder's version and the text of the tile
        /// shader, which is not among the exported files but changes how the scene looks.
        /// </summary>
        private static string Stamp(JObject layout)
        {
            var shader = File.Exists(TileShaderPath) ? Hash128.Compute(File.ReadAllText(TileShaderPath)).ToString() : "";
            return ((string)layout["stamp"] ?? "") + "/" + BuilderVersion + "/" + shader;
        }

        private static string BuiltFrom()
        {
            try
            {
                return File.ReadAllText(BuiltFromFile).Trim();
            }
            catch (System.Exception)
            {
                return null;      // never built on this computer
            }
        }

        private static void SetBuiltFrom(string stamp)
        {
            Directory.CreateDirectory("UserSettings");
            File.WriteAllText(BuiltFromFile, stamp);
        }

        /// <summary>The scene cannot be saved or opened while the game is playing: say so instead of failing.</summary>
        private static bool StopPlayFirst()
        {
            if (!EditorApplication.isPlayingOrWillChangePlaymode) return false;
            EditorUtility.DisplayDialog("Hearthfield Ford",
                "Stop Play first (click the Play button again), then choose this menu item again.", "OK");
            return true;
        }

        private static string StampOnDisk()
        {
            try
            {
                return Stamp(JObject.Parse(File.ReadAllText(LayoutPath)));
            }
            catch (System.Exception)
            {
                return null;
            }
        }

        private static void AutoBuildOnce()
        {
            if (EditorApplication.isPlayingOrWillChangePlaymode) return;
            if (!File.Exists(LayoutPath)) return;
            var sceneExists = File.Exists(ScenePath);
            if (!sceneExists && SessionState.GetBool(AutoBuildKey, false)) return;
            string stamp = null;
            if (sceneExists)
            {
                // nothing to do while the scene was built from the files that are on disk now
                stamp = StampOnDisk();
                if (stamp == null || stamp == BuiltFrom() ||
                    stamp == SessionState.GetString(AskedKey, "")) return;
            }
            if (EditorApplication.isCompiling || EditorApplication.isUpdating ||
                AssetDatabase.LoadAssetAtPath<Mesh>(MeshesDir + "/RiverWater.omesh") == null)
            {
                // the meshes may still be importing on the very first open
                if (++_autoBuildTries < 60) EditorApplication.delayCall += AutoBuildOnce;
                return;
            }
            if (!sceneExists)
            {
                SessionState.SetBool(AutoBuildKey, true);
                Build();
                return;
            }
            // the scene was built from older models and textures than the ones on disk now
            SessionState.SetString(AskedKey, stamp);
            if (Application.isBatchMode) return;
            if (EditorUtility.DisplayDialog("Hearthfield Ford",
                    "The models and textures of Hearthfield Ford have been updated since this scene was built.\n\n" +
                    "Rebuild the scene now? It takes about a minute. Anything you changed in the scene by hand is replaced.",
                    "Rebuild", "Not now"))
                Build();
        }

        [MenuItem("Orthea/Open Hearthfield Ford scene", priority = 1)]
        public static void Open()
        {
            if (StopPlayFirst()) return;
            if (!File.Exists(ScenePath))
            {
                Build();
                return;
            }
            if (EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo())
                EditorSceneManager.OpenScene(ScenePath);
        }

        [MenuItem("Orthea/Build Hearthfield Ford scene", priority = 2)]
        public static void Build()
        {
            if (StopPlayFirst()) return;
            if (!File.Exists(LayoutPath))
            {
                EditorUtility.DisplayDialog("Hearthfield Ford", "Missing " + LayoutPath +
                    ". Run art/hearthfield-ford/export_unity.py first.", "OK");
                return;
            }
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;

            try
            {
                // the stamp is read from the files on disk, so Unity must have imported those same files first
                AssetDatabase.Refresh();
                _missing = 0;
                EditorUtility.DisplayProgressBar("Hearthfield Ford", "Project settings", 0.05f);
                ConfigureProject();
                EditorUtility.DisplayProgressBar("Hearthfield Ford", "Textures", 0.15f);
                ConfigureTextures();
                var layout = JObject.Parse(File.ReadAllText(LayoutPath));
                EditorUtility.DisplayProgressBar("Hearthfield Ford", "Materials", 0.35f);
                var materials = BuildMaterials(layout);
                EditorUtility.DisplayProgressBar("Hearthfield Ford", "Scene", 0.55f);
                BuildScene(layout, materials);
                // a scene with holes in it is not "built from these files": leave the stamp, so the question comes again
                if (_missing == 0) SetBuiltFrom(Stamp(layout));
                else
                    Debug.LogWarning("Hearthfield Ford: " + _missing + " textures, models or shaders were not ready, so " +
                                     "parts of the scene are missing. Choose Orthea > Build Hearthfield Ford scene again.");
            }
            finally
            {
                EditorUtility.ClearProgressBar();
            }
        }

        // ------------------------------------------------------------------ project

        private static void ConfigureProject()
        {
            // physically based lighting needs linear colour space
            if (PlayerSettings.colorSpace != ColorSpace.Linear) PlayerSettings.colorSpace = ColorSpace.Linear;
            // The lamps' strengths in the layout are linear, as Blender counts them. A new project reads a
            // lamp's colour times its strength as a gamma value instead: the lantern's 346 then came out
            // about a thousand times too bright and whited out a third of the picture, and the moon came out
            // seven times too weak.
            GraphicsSettings.lightsUseLinearIntensity = true;
            QualitySettings.shadows = ShadowQuality.All;
            QualitySettings.shadowResolution = ShadowResolution.VeryHigh;
            QualitySettings.shadowDistance = 90f;
            QualitySettings.shadowCascades = 4;
            QualitySettings.pixelLightCount = 16;
            QualitySettings.anisotropicFiltering = AnisotropicFiltering.ForceEnable;
            QualitySettings.lodBias = 2f;
            QualitySettings.softParticles = true;
        }

        private static void ConfigureTextures()
        {
            EnsurePuffTexture();
            foreach (var path in Directory.GetFiles(TexturesDir, "*.png"))
            {
                var assetPath = path.Replace('\\', '/');
                if (!(AssetImporter.GetAtPath(assetPath) is TextureImporter ti)) continue;
                var name = Path.GetFileNameWithoutExtension(assetPath);
                var changed = false;
                void Set<T>(T current, T wanted, System.Action<T> apply)
                {
                    if (EqualityComparer<T>.Default.Equals(current, wanted)) return;
                    apply(wanted);
                    changed = true;
                }
                var isNormal = name.EndsWith("_normal");
                // a cookie is the shape of a spot light's beam: Unity reads it from the picture's alpha
                var isCookie = name.StartsWith("cookie_");
                var isData = name.EndsWith("_rough") || name.EndsWith("_mask") || isCookie;
                Set(ti.textureType, isNormal ? TextureImporterType.NormalMap : TextureImporterType.Default, v => ti.textureType = v);
                Set(ti.sRGBTexture, !isNormal && !isData, v => ti.sRGBTexture = v);
                Set(ti.anisoLevel, 8, v => ti.anisoLevel = v);
                if (name == "sky_pano")
                {
                    Set(ti.maxTextureSize, 4096, v => ti.maxTextureSize = v);
                    Set(ti.mipmapEnabled, false, v => ti.mipmapEnabled = v);
                    Set(ti.wrapModeU, TextureWrapMode.Repeat, v => ti.wrapModeU = v);
                    Set(ti.wrapModeV, TextureWrapMode.Clamp, v => ti.wrapModeV = v);
                    Set(ti.textureCompression, TextureImporterCompression.CompressedHQ, v => ti.textureCompression = v);
                }
                else
                {
                    // a sheet of tile versions can be 4096 on its long side (16 log courses of 256 x 1024),
                    // and the rune stone's carving is a band six times as tall as it is wide
                    // and the mountain is one picture of the whole ring round the valley, 8192 wide so its trees
                    // keep their strokes
                    var tall = name.StartsWith("tiles_") || name.StartsWith("runes_");
                    var ring = name.StartsWith("mountain_");
                    Set(ti.maxTextureSize, ring ? 8192 : tall ? 4096 : 2048, v => ti.maxTextureSize = v);
                    // the carving and the cookies are single pictures: nothing of them may show beyond their border
                    var clamp = name == "puff" || name.StartsWith("runes_") || isCookie;
                    // the mountain and the roof slopes are laid on once from foot to top, and repeat only across
                    var once = name.StartsWith("mountain_") || name.StartsWith("roofslope_");
                    Set(ti.wrapModeU, clamp ? TextureWrapMode.Clamp : TextureWrapMode.Repeat, v => ti.wrapModeU = v);
                    Set(ti.wrapModeV, clamp || once ? TextureWrapMode.Clamp : TextureWrapMode.Repeat, v => ti.wrapModeV = v);
                }
                if (isCookie)
                {
                    Set(ti.alphaSource, TextureImporterAlphaSource.FromGrayScale, v => ti.alphaSource = v);
                    Set(ti.mipmapEnabled, false, v => ti.mipmapEnabled = v);
                    Set(ti.textureCompression, TextureImporterCompression.Uncompressed, v => ti.textureCompression = v);
                }
                if (name.StartsWith("spruce") || name == "puff")
                {
                    Set(ti.alphaIsTransparency, true, v => ti.alphaIsTransparency = v);
                    Set(ti.mipMapsPreserveCoverage, name.StartsWith("spruce"), v => ti.mipMapsPreserveCoverage = v);
                    Set(ti.alphaTestReferenceValue, 0.45f, v => ti.alphaTestReferenceValue = v);
                }
                if (changed) ti.SaveAndReimport();
            }
        }

        /// <summary>A soft round puff used by the snow, mist and smoke particles.</summary>
        private static void EnsurePuffTexture()
        {
            var path = TexturesDir + "/puff.png";
            if (File.Exists(path)) return;
            const int size = 128;
            var tex = new Texture2D(size, size, TextureFormat.RGBA32, false);
            var px = new Color32[size * size];
            for (var y = 0; y < size; y++)
            for (var x = 0; x < size; x++)
            {
                var dx = (x + 0.5f) / size * 2f - 1f;
                var dy = (y + 0.5f) / size * 2f - 1f;
                var r = Mathf.Sqrt(dx * dx + dy * dy);
                var a = Mathf.Clamp01(1f - r);
                a = a * a * (3f - 2f * a);
                px[y * size + x] = new Color32(255, 255, 255, (byte)(a * 255));
            }
            tex.SetPixels32(px);
            File.WriteAllBytes(path, tex.EncodeToPNG());
            Object.DestroyImmediate(tex);
            AssetDatabase.ImportAsset(path);
        }

        // ------------------------------------------------------------------ materials

        private static Texture2D Tex(string file)
        {
            if (string.IsNullOrEmpty(file)) return null;
            var tex = AssetDatabase.LoadAssetAtPath<Texture2D>(TexturesDir + "/" + file);
            if (tex == null) _missing++;
            return tex;
        }

        private static Color Linear(JToken arr, float alpha = 1f)
        {
            if (arr == null || arr.Type != JTokenType.Array || !arr.Any()) return Color.black;
            return new Color((float)arr[0], (float)arr[1], (float)arr[2], alpha);
        }

        /// <summary>Colours in the layout file are linear; material colours are authored in sRGB.</summary>
        private static Color ToGamma(Color linear)
        {
            return new Color(Mathf.LinearToGammaSpace(linear.r), Mathf.LinearToGammaSpace(linear.g),
                Mathf.LinearToGammaSpace(linear.b), linear.a);
        }

        /// <summary>A black texture: as an occlusion map it lets the strength alone set the occlusion.</summary>
        private static Texture2D NoAmbient()
        {
            var path = $"{TexturesDir}/NoAmbient.asset";
            var texture = AssetDatabase.LoadAssetAtPath<Texture2D>(path);
            if (texture != null) return texture;
            texture = new Texture2D(4, 4, TextureFormat.RGBA32, false) { name = "NoAmbient" };
            texture.SetPixelData(new byte[4 * 4 * 4], 0);
            texture.Apply(false, false);
            AssetDatabase.CreateAsset(texture, path);
            return texture;
        }

        /// <summary>
        /// The noise that breaks up the haze, as the exporter sampled it from the Blender scene (one byte per
        /// sample, x running fastest, then height, then depth), as a 3D texture asset. Null if it is missing.
        /// </summary>
        private static Texture3D HazeNoise(JToken noise)
        {
            if (noise == null) return null;
            var size = (JArray)noise["size"];
            int nx = (int)size[0], ny = (int)size[1], nz = (int)size[2];
            var source = $"{TexturesDir}/{(string)noise["file"]}";
            if (!File.Exists(source))
            {
                Debug.LogWarning("Hearthfield Ford: the haze noise " + source + " is missing, so the haze is even.");
                return null;
            }
            var bytes = File.ReadAllBytes(source);
            if (bytes.Length != nx * ny * nz)
            {
                Debug.LogWarning($"Hearthfield Ford: the haze noise has {bytes.Length} samples, not {nx}x{ny}x{nz}.");
                return null;
            }
            var texture = new Texture3D(nx, ny, nz, TextureFormat.R8, false)
            {
                name = "HazeNoise", wrapMode = TextureWrapMode.Clamp, filterMode = FilterMode.Bilinear
            };
            texture.SetPixelData(bytes, 0);
            texture.Apply(false, false);
            var path = $"{TexturesDir}/HazeNoise.asset";
            AssetDatabase.DeleteAsset(path);
            AssetDatabase.CreateAsset(texture, path);
            return texture;
        }

        /// <summary>
        /// The haze map, as the exporter wrote it from the Blender scene: for each cell over the haze box's floor,
        /// the height of what the haze lies on there (the ground, or the water over it) and the share of the haze
        /// that lies there, as two half floats, x running fastest, then depth, from the box's south-west corner.
        /// As a 2D texture asset; null if it is missing.
        /// </summary>
        private static Texture2D HazeMap(JToken map)
        {
            if (map == null) return null;
            var size = (JArray)map["size"];
            int nx = (int)size[0], nz = (int)size[1];
            var source = $"{TexturesDir}/{(string)map["file"]}";
            if (!File.Exists(source))
            {
                Debug.LogWarning("Hearthfield Ford: the haze map " + source + " is missing, so the haze lies evenly on the floor of its box.");
                return null;
            }
            var bytes = File.ReadAllBytes(source);
            if (bytes.Length != nx * nz * 4)
            {
                Debug.LogWarning($"Hearthfield Ford: the haze map has {bytes.Length} bytes, not {nx}x{nz} cells of two half floats.");
                return null;
            }
            var texture = new Texture2D(nx, nz, TextureFormat.RGHalf, false, true)
            {
                name = "HazeMap", wrapMode = TextureWrapMode.Clamp, filterMode = FilterMode.Bilinear
            };
            texture.SetPixelData(bytes, 0);
            texture.Apply(false, false);
            var path = $"{TexturesDir}/HazeMap.asset";
            AssetDatabase.DeleteAsset(path);
            AssetDatabase.CreateAsset(texture, path);
            return texture;
        }

        /// <summary>
        /// The light the haze scatters besides the ambient: the moon's, and the glow of the lamps that stand in
        /// the open (a point lamp's power times the share of its light that gets out into the air, times the
        /// layout's lamp_glow, over 16 pi squared: what the haze's glow integral needs).
        /// </summary>
        private static void HazeLights(OrtheaHaze haze, JArray lights, float lampGlow)
        {
            var positions = new List<Vector4>();
            var colors = new List<Vector4>();
            foreach (var l in lights)
            {
                if ((string)l["kind"] == "directional" && (string)l["name"] == "Moonlight")
                {
                    // Unity's light strength leaves out the 1/pi of the diffuse term; the haze wants irradiance
                    var e = Linear(l["color"]) * (float)l["intensity"] * Mathf.PI;
                    haze.moonLight = new Vector3(e.r, e.g, e.b);
                    haze.moonDirection = V3(l["dir"]).normalized;
                    continue;
                }
                var power = (float?)l["power"] ?? 0f;
                var open = (float?)l["open"] ?? 0f;
                if (power <= 0f || open <= 0f || lampGlow <= 0f || positions.Count == OrtheaHaze.MaxLamps) continue;
                var c = Linear(l["color"]) * (power * open * lampGlow / (16f * Mathf.PI * Mathf.PI));
                positions.Add(V3(l["pos"]));
                colors.Add(new Vector4(c.r, c.g, c.b, 0f));
            }
            haze.lampPositions = positions.ToArray();
            haze.lampColors = colors.ToArray();
        }

        private static Material LoadOrCreate(string path, Shader shader)
        {
            var mat = AssetDatabase.LoadAssetAtPath<Material>(path);
            if (mat == null)
            {
                mat = new Material(shader);
                AssetDatabase.CreateAsset(mat, path);
            }
            else
            {
                mat.shader = shader;
            }
            return mat;
        }

        /// <summary>
        /// The shader that shows a different version of a tile in every tile cell (TileVariants.shader),
        /// or null when it cannot be used here. The materials then fall back to the Standard shader.
        /// </summary>
        private static Shader TileShader()
        {
            var shader = Shader.Find(TileShaderName);
            if (shader == null && File.Exists(TileShaderPath)) _missing++;      // on disk, but Unity has not imported it yet
            if (shader != null && shader.isSupported && !ShaderUtil.ShaderHasError(shader)) return shader;
            Debug.LogWarning("Hearthfield Ford: the shader " + TileShaderName +
                             (shader == null ? " was not found" : " does not work on this computer") +
                             ". Snow, walls, bark and stone use the Standard shader instead and repeat their tile versions in a fixed order.");
            return null;
        }

        private static Dictionary<string, Material> BuildMaterials(JObject layout)
        {
            Directory.CreateDirectory(MaterialsDir);
            var standard = Shader.Find("Standard");
            var tileShader = TileShader();
            var result = new Dictionary<string, Material>();
            foreach (var spec in (JArray)layout["materials"])
            {
                var name = (string)spec["name"];
                // "tiles" is set when the material's textures are tile sheets: several versions of one tile
                // side by side (made by art/hearthfield-ford/tileset.py)
                var sheet = spec["tiles"] as JObject;
                var tint = Linear(spec["tint"]);
                var transmission = (float?)spec["transmission"] ?? 0f;
                var emissionStrength = (float?)spec["emission_strength"] ?? 0f;
                var cutout = (bool?)spec["alpha"] == true;
                // the tile shader is plain and opaque; a see-through or glowing material keeps the Standard shader
                var mixesTiles = sheet != null && tileShader != null && !cutout && transmission <= 0.01f &&
                                 emissionStrength <= 0f;
                var mat = LoadOrCreate($"{MaterialsDir}/{name}.mat", mixesTiles ? tileShader : standard);
                mat.shaderKeywords = new string[0];
                mat.enableInstancing = true;

                var albedo = Tex((string)spec["albedo"]);
                var normal = Tex((string)spec["normal"]);
                mat.SetTexture("_MainTex", albedo);
                mat.SetTexture("_BumpMap", normal);
                mat.mainTextureScale = Vector2.one;
                mat.SetFloat("_BumpScale", (float?)spec["normal_strength"] ?? 1f);
                mat.SetFloat("_Metallic", (float?)spec["metal"] ?? 0f);
                mat.SetFloat("_Glossiness", 1f - ((float?)spec["rough"] ?? 0.8f));
                // The Blender scene's ambient light reaches far less into a tree, under the eaves or into the
                // folds of a cloak than onto open snow, and Unity's ambient does not know that. Each material
                // takes the share of Unity's ambient that it gets in the Blender render (measured by
                // export_unity.py) as its occlusion, which Unity applies to the ambient and the reflections.
                var ambientShare = Mathf.Clamp((float?)spec["ambient_share"] ?? 1f, 0.05f, 1f);
                if (mixesTiles)
                {
                    mat.SetFloat("_AmbientShare", ambientShare);
                    // the shader picks a version per tile cell; it has none of the Standard shader's other settings
                    mat.SetVector("_Sheet", new Vector4((float)sheet["cols"], (float)sheet["rows"],
                        (float)sheet["cells"], (float)sheet["seed"]));
                    mat.SetColor("_Color", ToGamma(tint));
                    mat.SetOverrideTag("RenderType", "");
                    mat.renderQueue = -1;
                    mat.globalIlluminationFlags = MaterialGlobalIlluminationFlags.EmissiveIsBlack;
                    EditorUtility.SetDirty(mat);
                    result[name] = mat;
                    continue;
                }
                if (sheet != null)
                {
                    // Without the tile shader the whole sheet repeats: the versions come round in a fixed
                    // order. They still fit together, and the picture still repeats far less than one tile.
                    mat.mainTextureScale = new Vector2((float)sheet["cells"] / (float)sheet["cols"],
                        (float)sheet["cells"] / (float)sheet["rows"]);
                }
                if (normal != null) mat.EnableKeyword("_NORMALMAP");
                mat.SetFloat("_GlossMapScale", 1f);
                // the Standard shader's occlusion is its map's green, drawn towards 1 by 1 - strength: with a
                // black map, the occlusion is the strength's complement
                mat.SetTexture("_OcclusionMap", ambientShare < 1f ? NoAmbient() : null);
                mat.SetFloat("_OcclusionStrength", 1f - ambientShare);

                // The rune stone's carving: a darkening and a relief drawn over the granite. They are laid out
                // on the mesh's second UV set, the band on the stone's dressed face.
                var detailAlbedo = Tex((string)spec["detail_albedo"]);
                var detailNormal = Tex((string)spec["detail_normal"]);
                var carved = detailAlbedo != null || detailNormal != null;
                mat.SetTexture("_DetailAlbedoMap", detailAlbedo);
                mat.SetTexture("_DetailNormalMap", detailNormal);
                mat.SetTextureScale("_DetailAlbedoMap", Vector2.one);
                mat.SetFloat("_DetailNormalMapScale", 1f);
                mat.SetFloat("_UVSec", carved ? 1f : 0f);
                if (carved) mat.EnableKeyword("_DETAIL_MULX2");

                var emission = spec["emission"];
                if (emissionStrength > 0f && emission != null && emission.HasValues)
                {
                    // same radiance as in the Blender render; the camera applies the same exposure. In Blender
                    // a material with a picture that is not cut out glows in the picture times its tint (the
                    // window panes and their bars, the stone of the lantern pillar), so it does here too
                    var pictured = albedo != null && !cutout;
                    var e = (pictured ? tint : Linear(emission)) * emissionStrength;
                    mat.SetTexture("_EmissionMap", pictured ? albedo : null);
                    mat.SetColor("_EmissionColor", ToGamma(e));
                    mat.EnableKeyword("_EMISSION");
                    mat.globalIlluminationFlags = MaterialGlobalIlluminationFlags.None;
                }
                else
                {
                    mat.SetTexture("_EmissionMap", null);
                    mat.SetColor("_EmissionColor", Color.black);
                    mat.globalIlluminationFlags = MaterialGlobalIlluminationFlags.EmissiveIsBlack;
                }

                if (cutout && SoftAlpha.Contains(name))
                {
                    // a thin skin whose picture is see-through in part (the rime on the ford's stones, a thin
                    // veil everywhere and thicker patches): blended over what lies under it, as in Blender
                    mat.SetFloat("_Mode", 2);
                    mat.SetOverrideTag("RenderType", "Transparent");
                    mat.SetInt("_SrcBlend", (int)BlendMode.SrcAlpha);
                    mat.SetInt("_DstBlend", (int)BlendMode.OneMinusSrcAlpha);
                    mat.SetInt("_ZWrite", 0);
                    mat.EnableKeyword("_ALPHABLEND_ON");
                    mat.renderQueue = (int)RenderQueue.Transparent;
                    mat.SetColor("_Color", ToGamma(tint));
                }
                else if (cutout)
                {
                    // spruce needle cards: alpha cutout
                    mat.SetFloat("_Mode", 1);
                    mat.SetOverrideTag("RenderType", "TransparentCutout");
                    mat.SetInt("_SrcBlend", (int)BlendMode.One);
                    mat.SetInt("_DstBlend", (int)BlendMode.Zero);
                    mat.SetInt("_ZWrite", 1);
                    mat.SetFloat("_Cutoff", 0.45f);
                    mat.EnableKeyword("_ALPHATEST_ON");
                    mat.renderQueue = (int)RenderQueue.AlphaTest;
                    mat.SetColor("_Color", ToGamma(tint));
                }
                else if (transmission > 0.01f)
                {
                    // ice: premultiplied transparency keeps a glassy highlight
                    mat.SetFloat("_Mode", 3);
                    mat.SetOverrideTag("RenderType", "Transparent");
                    mat.SetInt("_SrcBlend", (int)BlendMode.One);
                    mat.SetInt("_DstBlend", (int)BlendMode.OneMinusSrcAlpha);
                    mat.SetInt("_ZWrite", 0);
                    mat.EnableKeyword("_ALPHAPREMULTIPLY_ON");
                    mat.renderQueue = (int)RenderQueue.Transparent;
                    mat.SetColor("_Color", ToGamma(new Color(tint.r, tint.g, tint.b, 1f - transmission * 0.55f)));
                }
                else
                {
                    mat.SetFloat("_Mode", 0);
                    mat.SetOverrideTag("RenderType", "");
                    mat.SetInt("_SrcBlend", (int)BlendMode.One);
                    mat.SetInt("_DstBlend", (int)BlendMode.Zero);
                    mat.SetInt("_ZWrite", 1);
                    mat.renderQueue = -1;
                    mat.SetColor("_Color", ToGamma(tint));
                }

                if (name == "RiverWater")
                {
                    // a dark mirror with two scrolling ripple layers (AreaShowcase scrolls them)
                    mat.SetTexture("_DetailNormalMap", normal);
                    mat.SetTextureScale("_DetailNormalMap", new Vector2(2.7f, 2.3f));
                    mat.SetFloat("_DetailNormalMapScale", 0.5f);
                    mat.EnableKeyword("_DETAIL_MULX2");
                    mat.SetFloat("_Glossiness", 0.94f);
                }
                EditorUtility.SetDirty(mat);
                result[name] = mat;
            }

            var sky = LoadOrCreate($"{MaterialsDir}/SkyDome.mat", Shader.Find("Orthea/SkyDome"));
            sky.SetTexture("_MainTex", Tex("sky_pano.png"));
            // the Blender camera sees the sky at its world strength, then the scene exposure
            sky.SetFloat("_Intensity", (float?)layout["sky_strength"] ?? 1f);
            result["SkyDome"] = sky;
            // in the Blender world, whatever mirrors the sky sees it at a fraction of its strength: the
            // reference's water is darker than its sky
            var mirrorSky = LoadOrCreate($"{MaterialsDir}/SkyDomeMirror.mat", Shader.Find("Orthea/SkyDome"));
            mirrorSky.SetTexture("_MainTex", Tex("sky_pano.png"));
            mirrorSky.SetFloat("_Intensity", ((float?)layout["sky_strength"] ?? 1f) * ((float?)layout["water_sky"] ?? 1f));
            // drawn just before the camera's dome, so that where a view shows both (the Scene view), the
            // camera's dome covers it
            mirrorSky.renderQueue = sky.shader.renderQueue - 1;
            EditorUtility.SetDirty(sky);
            EditorUtility.SetDirty(mirrorSky);
            result["SkyDomeMirror"] = mirrorSky;

            var puff = Shader.Find("Orthea/SoftParticle");
            result["SnowParticle"] = ParticleMaterial("SnowParticle", puff, new Color(0.92f, 0.94f, 1f, 0.9f), 0.2f);
            result["MistParticle"] = ParticleMaterial("MistParticle", puff, new Color(0.62f, 0.66f, 0.84f, 0.16f), 3f);
            result["SmokeParticle"] = ParticleMaterial("SmokeParticle", puff, new Color(0.5f, 0.5f, 0.62f, 0.22f), 1.5f);
            AssetDatabase.SaveAssets();
            return result;
        }

        /// <summary>
        /// The forest (export_unity.py, tree_layout): every tree a LODGroup of its prototype (LOD0), a lighter
        /// tree (LOD1) and two crossed cards (LOD2), switching at the distances the export gives each tree for
        /// the game camera's field of view and the LOD bias set above, and culled further off. A tree that is
        /// only ever seen from afar is its cards alone. The prototype casts its shadow through a shadow-only copy
        /// of LOD1, LOD1 casts its own, the cards none. The trees share their meshes and materials and are drawn
        /// with GPU instancing (every material has it on), so they are not marked static for batching. A tree
        /// one can walk into (inside the boundary, or just outside it: the export gives it a trunk) has a capsule
        /// round its trunk on TrunkLayer.
        /// </summary>
        private static void BuildForest(JObject layout, Dictionary<string, Material[]> meshMaterials, Transform parent)
        {
            if (!(layout["trees"] is JObject trees)) return;
            var protos = new List<TreeProto>();
            foreach (var p in (JArray)trees["protos"])
            {
                var proto = new TreeProto
                {
                    Name = (string)p["name"], Size = (float)p["size"], Mid = (float)p["mid"],
                    Height = (float)p["height"], Meshes = new Mesh[3], Materials = new Material[3][],
                };
                var lods = (JArray)p["lods"];
                for (var i = 0; i < 3; i++)
                {
                    var meshName = (string)lods[i];
                    proto.Meshes[i] = AssetDatabase.LoadAssetAtPath<Mesh>($"{MeshesDir}/{meshName}.omesh");
                    if (proto.Meshes[i] == null)
                    {
                        Debug.LogWarning($"Hearthfield Ford: mesh {meshName} is missing");
                        _missing++;
                    }
                    proto.Materials[i] = meshMaterials.TryGetValue(meshName, out var mats) ? mats : null;
                }
                protos.Add(proto);
            }
            var tanHalf = Mathf.Tan(Mathf.Deg2Rad * (float)trees["fov"] * 0.5f);
            var bias = (float)trees["bias"];
            var cull = (float)trees["cull"];
            // the height on the screen (Unity's screenRelativeTransitionHeight) at which a tree this many metres
            // big shows at this distance from the game camera, Unity's LOD bias taken into account
            float ScreenHeight(float size, float distance) => Mathf.Clamp(bias * size / (2f * distance * tanHalf), 0.0001f, 1f);
            float F(string text) => float.Parse(text, System.Globalization.CultureInfo.InvariantCulture);

            var walkable = 0;
            var rows = (JArray)trees["instances"];
            for (var n = 0; n < rows.Count; n++)
            {
                // "prototype first-LOD x y z turn scale trunk near card"
                var f = ((string)rows[n]).Split(' ');
                var proto = protos[int.Parse(f[0])];
                var cardsOnly = int.Parse(f[1]) >= 2;
                var scale = F(f[6]);
                var trunk = F(f[7]);
                var go = new GameObject($"{proto.Name} {n}");
                go.transform.SetParent(parent, false);
                go.transform.localPosition = new Vector3(F(f[2]), F(f[3]), F(f[4]));
                go.transform.localRotation = Quaternion.Euler(0f, F(f[5]), 0f);
                go.transform.localScale = Vector3.one * scale;
                var size = proto.Size * scale;
                var group = go.AddComponent<LODGroup>();
                group.localReferencePoint = new Vector3(0f, proto.Mid, 0f);
                group.size = proto.Size;
                group.fadeMode = LODFadeMode.None;
                var cards = TreePart(go, proto, 2, ShadowCastingMode.Off, "Cards");
                var culled = ScreenHeight(size, cull);
                if (cardsOnly)
                {
                    group.SetLODs(new[] { new LOD(culled, new[] { cards }) });
                }
                else
                {
                    var near = F(f[8]);
                    var card = F(f[9]);
                    var lod0 = TreePart(go, proto, 0, ShadowCastingMode.Off, "LOD0");
                    var proxy = TreePart(go, proto, 1, ShadowCastingMode.ShadowsOnly, "LOD0 shadow");
                    var lod1 = TreePart(go, proto, 1, ShadowCastingMode.On, "LOD1");
                    var h0 = ScreenHeight(size, near);
                    var h1 = Mathf.Min(ScreenHeight(size, card), h0 * 0.99f);
                    group.SetLODs(new[]
                    {
                        new LOD(h0, new[] { lod0, proxy }),
                        new LOD(h1, new[] { lod1 }),
                        new LOD(Mathf.Min(culled, h1 * 0.99f), new[] { cards }),
                    });
                }
                if (trunk > 0f)
                {
                    // the trunk one walks into, up to a little over head height (local units: the tree is scaled)
                    var trunkGo = new GameObject("Trunk") { layer = TrunkLayer };
                    trunkGo.transform.SetParent(go.transform, false);
                    var capsule = trunkGo.AddComponent<CapsuleCollider>();
                    var height = Mathf.Min(3f / scale, proto.Height);
                    capsule.direction = 1;
                    capsule.radius = trunk / scale;
                    capsule.height = Mathf.Max(height, 2f * capsule.radius);
                    capsule.center = new Vector3(0f, height * 0.5f, 0f);
                    walkable++;
                }
            }
            Debug.Log($"Hearthfield Ford: {rows.Count} trees, {walkable} with a trunk one walks into");
        }

        private sealed class TreeProto
        {
            public string Name;
            public float Size, Mid, Height;
            public Mesh[] Meshes;
            public Material[][] Materials;
        }

        /// What is drawn from a lighter mesh beyond some distance from the camera (export_unity.py's "far": the hero
        /// tile, whose fine grid carries the prints, which no one sees from there): a LODGroup of the object's own
        /// renderer and of a child that draws the lighter mesh, switching at that distance as the trees switch (the
        /// game camera's field of view and the LOD bias from the forest's layout). The collider stays the fine mesh.
        private static void FarLod(GameObject go, MeshRenderer near, Mesh mesh, JToken far, JToken trees,
                                   Dictionary<string, Material[]> meshMaterials)
        {
            var farName = (string)far["mesh"];
            var farMesh = AssetDatabase.LoadAssetAtPath<Mesh>($"{MeshesDir}/{farName}.omesh");
            if (farMesh == null)
            {
                Debug.LogWarning($"Hearthfield Ford: mesh {farName} is missing");
                _missing++;
                return;
            }
            // on its object's layer, so that the same lamps light it
            var child = new GameObject("Far") { layer = go.layer };
            child.transform.SetParent(go.transform, false);
            child.AddComponent<MeshFilter>().sharedMesh = farMesh;
            var mr = child.AddComponent<MeshRenderer>();
            mr.sharedMaterials = meshMaterials.TryGetValue(farName, out var mats) ? mats : near.sharedMaterials;
            GameObjectUtility.SetStaticEditorFlags(child, StaticEditorFlags.BatchingStatic | StaticEditorFlags.OccluderStatic |
                                                          StaticEditorFlags.OccludeeStatic | StaticEditorFlags.ReflectionProbeStatic);
            var fov = trees != null && trees["fov"] != null ? (float)trees["fov"] : 60f;
            var bias = trees != null && trees["bias"] != null ? (float)trees["bias"] : 2f;
            var bounds = mesh.bounds;
            var size = Mathf.Max(bounds.size.x, Mathf.Max(bounds.size.y, bounds.size.z));
            var height = Mathf.Clamp(bias * size / (2f * (float)far["at"] * Mathf.Tan(Mathf.Deg2Rad * fov * 0.5f)), 0.0001f, 1f);
            var group = go.AddComponent<LODGroup>();
            group.localReferencePoint = bounds.center;
            group.size = size;
            group.fadeMode = LODFadeMode.None;
            group.SetLODs(new[] { new LOD(height, new Renderer[] { near }), new LOD(0f, new Renderer[] { mr }) });
        }

        private static Renderer TreePart(GameObject tree, TreeProto proto, int lod, ShadowCastingMode shadows, string name)
        {
            var go = new GameObject(name);
            go.transform.SetParent(tree.transform, false);
            go.AddComponent<MeshFilter>().sharedMesh = proto.Meshes[lod];
            var mr = go.AddComponent<MeshRenderer>();
            if (proto.Materials[lod] != null) mr.sharedMaterials = proto.Materials[lod];
            mr.shadowCastingMode = shadows;
            return mr;
        }

        private static Material ParticleMaterial(string name, Shader shader, Color tint, float softness)
        {
            var mat = LoadOrCreate($"{MaterialsDir}/{name}.mat", shader);
            mat.SetTexture("_MainTex", Tex("puff.png"));
            mat.SetColor("_Tint", tint);
            mat.SetFloat("_Softness", softness);
            EditorUtility.SetDirty(mat);
            return mat;
        }

        // ------------------------------------------------------------------ scene

        private static Vector3 V3(JToken t) => new Vector3((float)t[0], (float)t[1], (float)t[2]);

        private static void BuildScene(JObject layout, Dictionary<string, Material> materials)
        {
            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var root = new GameObject(AreaShowcase.RootName);
            var showcase = root.AddComponent<AreaShowcase>();
            var groups = new Dictionary<string, Transform>();
            Transform Group(string name)
            {
                if (groups.TryGetValue(name, out var t)) return t;
                t = new GameObject(name).transform;
                t.SetParent(root.transform, false);
                groups[name] = t;
                return t;
            }

            var meshMaterials = new Dictionary<string, Material[]>();
            foreach (var m in (JArray)layout["meshes"])
            {
                meshMaterials[(string)m["name"]] = m["materials"]
                    .Select(n => materials.TryGetValue((string)n, out var mat) ? mat : materials.Values.First())
                    .ToArray();
            }

            // Blender's light linking: a lamp can leave some things alone, or light one thing and nothing else.
            // The things lamps name go on layers of their own, and the lamps' culling masks do the rest.
            //
            // Under deferred shading Unity can keep lamps off at most four layers in all: it marks them in four
            // stencil bits. So a lamp that lights one thing alone does not leave out the 31 other layers. It
            // leaves out only the ones in use: the Default layer, where everything else is, and the other
            // linked things. Default then counts as one of the four.
            //
            // That leaves three layers, so the export sorts the things lamps name into groups that can share one:
            // no lamp that reaches one of them would light them differently (export_unity.py, link_groups). Each
            // group gets a layer. An older layout without groups gives each thing a layer of its own.
            var lampsForOneThing = ((JArray)layout["lights"]).Any(l => (l["only"] as JArray)?.Count > 0);
            var linkLayersFree = lampsForOneThing ? LinkLayers.Length - 1 : LinkLayers.Length;
            var sharing = new List<List<string>>();
            if (layout["link_groups"] is JArray linkGroups)
                sharing.AddRange(linkGroups.Select(g => g.Select(n => (string)n).ToList()));
            else
                foreach (var l in (JArray)layout["lights"])
                foreach (var key in new[] { "only", "skip" })
                foreach (var n in l[key] as JArray ?? new JArray())
                    if (!sharing.Any(g => g.Contains((string)n))) sharing.Add(new List<string> { (string)n });
            var linkLayer = new Dictionary<string, int>();
            for (var g = 0; g < sharing.Count; g++)
            foreach (var linked in sharing[g])
            {
                if (g < linkLayersFree) linkLayer[linked] = LinkLayers[g];
                else Debug.LogWarning("Hearthfield Ford: no layer left for " + linked + ", so lamps cannot leave it out.");
            }
            var linkedLayers = linkLayer.Values.Aggregate(0, (mask, layer) => mask | 1 << layer);
            int LinkMask(JToken names)
            {
                var mask = 0;
                foreach (var n in names as JArray ?? new JArray())
                    if (linkLayer.TryGetValue((string)n, out var layer)) mask |= 1 << layer;
                return mask;
            }
            int LampMask(JToken lamp)
            {
                var only = LinkMask(lamp["only"]);
                var skip = LinkMask(lamp["skip"]);
                if (only != 0) skip |= (1 | linkedLayers) & ~only;
                return ~skip;
            }

            GameObject wanderer = null;
            GameObject riverWater = null;
            // what stands at infinity (the moon): hung on the sky dome below, at its offset from the camera
            var skyBound = new List<KeyValuePair<GameObject, Vector3>>();
            foreach (var o in (JArray)layout["objects"])
            {
                var meshName = (string)o["mesh"];
                var mesh = AssetDatabase.LoadAssetAtPath<Mesh>($"{MeshesDir}/{meshName}.omesh");
                if (mesh == null)
                {
                    Debug.LogWarning($"Hearthfield Ford: mesh {meshName} is missing");
                    _missing++;
                    continue;
                }
                var group = (string)o["group"];
                var go = new GameObject((string)o["name"]);
                go.transform.SetParent(Group(group), false);
                go.transform.localPosition = V3(o["pos"]);
                var q = o["rot"];
                go.transform.localRotation = new Quaternion((float)q[0], (float)q[1], (float)q[2], (float)q[3]);
                go.transform.localScale = V3(o["scale"]);
                if ((bool?)o["render"] == false)
                {
                    // there for the physics alone (the Blockers group: the walls round the deep water, the boxes
                    // round the crests of ice): a collider and nothing drawn, on the layer the export names. The
                    // deep water's walls are on Ignore Raycast, so the follow camera's cast passes through them.
                    if ((bool?)o["box"] == true)
                    {
                        var box = go.AddComponent<BoxCollider>();
                        box.center = mesh.bounds.center;
                        box.size = mesh.bounds.size;
                    }
                    else go.AddComponent<MeshCollider>().sharedMesh = mesh;
                    go.layer = (int?)o["layer"] ?? 0;
                    continue;
                }
                go.AddComponent<MeshFilter>().sharedMesh = mesh;
                var mr = go.AddComponent<MeshRenderer>();
                mr.sharedMaterials = meshMaterials.TryGetValue(meshName, out var mats) ? mats : new[] { materials.Values.First() };
                // what casts no shadow in the Blender scene casts none here: the trodden snow, a skin lying on the
                // ground (its group, Paths, has no collider either), and the glass round the village's lamps
                if ((bool?)o["cast"] == false) mr.shadowCastingMode = ShadowCastingMode.Off;
                if (meshName == "RiverWater")
                {
                    riverWater = go;
                    mr.shadowCastingMode = ShadowCastingMode.Off;
                    showcase.water = mr.sharedMaterial;
                }
                if (meshName == "Moon") mr.shadowCastingMode = ShadowCastingMode.Off;
                if ((bool?)o["collider"] == true) go.AddComponent<MeshCollider>().sharedMesh = mesh;
                if (linkLayer.TryGetValue(go.name, out var linkedLayer)) go.layer = linkedLayer;
                if (o["far"] != null) FarLod(go, mr, mesh, o["far"], layout["trees"], meshMaterials);
                if (group == "Character")
                {
                    wanderer = go;
                }
                else if (o["sky_offset"] != null)
                {
                    // it moves with the camera, so it is not static (static batching would fix it in place)
                    skyBound.Add(new KeyValuePair<GameObject, Vector3>(go, V3(o["sky_offset"])));
                }
                else
                {
                    GameObjectUtility.SetStaticEditorFlags(go, StaticEditorFlags.BatchingStatic | StaticEditorFlags.OccluderStatic |
                                                               StaticEditorFlags.OccludeeStatic | StaticEditorFlags.ReflectionProbeStatic);
                }
            }

            // ---- the houses' doors: a marker on the ground at each threshold, facing out of the door, for the
            // game to find them by (the width, the height under the lintel and the threshold's height are in the
            // export's "doors")
            if (layout["doors"] is JArray doors)
            {
                foreach (var d in doors)
                {
                    var marker = new GameObject((string)d["name"]);
                    marker.transform.SetParent(Group("Doors"), false);
                    marker.transform.localPosition = V3(d["pos"]);
                    marker.transform.localRotation = Quaternion.Euler(0f, (float)d["heading"], 0f);
                }
            }

            BuildForest(layout, meshMaterials, Group("Forest"));
            showcase.cameraBlockers = Physics.DefaultRaycastLayers & ~(1 << TrunkLayer);

            // ---- player
            var playerData = layout["player"];
            var player = new GameObject("Player");
            player.transform.SetParent(root.transform, false);
            player.transform.position = V3(playerData["pos"]);
            player.transform.rotation = Quaternion.Euler(0, (float)playerData["yaw_deg"], 0);
            // the game's walker (SpeedTest.cs, MakePlayer): its capsule's height, radius, step, slope limit and
            // skin, so that what one can walk here is what one can walk in the game (and what walkcheck.py tests).
            // Its centre stands 3 cm higher than the game's, so the wanderer's soles still rest 1 cm over the snow
            var cc = player.AddComponent<CharacterController>();
            cc.height = 1.8f;
            cc.radius = 0.35f;
            cc.center = new Vector3(0, 0.93f, 0);
            cc.stepOffset = 0.4f;
            cc.slopeLimit = 45f;
            cc.skinWidth = 0.04f;
            if (wanderer != null) wanderer.transform.SetParent(player.transform, true);
            showcase.player = player.transform;

            // ---- camera
            var camData = layout["camera"];
            var camGo = new GameObject("Main Camera") { tag = "MainCamera" };
            camGo.transform.SetParent(root.transform, false);
            var cam = camGo.AddComponent<Camera>();
            var camPos = V3(camData["pos"]);
            var fwd = V3(camData["forward"]).normalized;
            camGo.transform.SetPositionAndRotation(camPos, Quaternion.LookRotation(fwd, V3(camData["up"])));
            cam.fieldOfView = (float)camData["fov"];
            cam.nearClipPlane = 0.08f;
            cam.farClipPlane = 1400f;
            cam.renderingPath = RenderingPath.DeferredShading;
            cam.allowHDR = true;
            cam.allowMSAA = false;
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = new Color(0.03f, 0.03f, 0.06f);
            cam.depthTextureMode = DepthTextureMode.Depth;
            camGo.AddComponent<AudioListener>();
            var post = camGo.AddComponent<OrtheaPostFX>();
            post.shader = Shader.Find("Hidden/Orthea/PostFX");
            var wl = layout["white_level"];
            if (wl != null && wl.HasValues)
                post.whiteBalance = new Color(1f / (float)wl[0], 1f / (float)wl[1], 1f / (float)wl[2]);
            post.exposure = (float?)layout["exposure"] ?? 0f;
            var bloom = layout["bloom"];
            if (bloom != null)
            {
                // Blender's threshold is before exposure; ours is after it
                post.bloomThreshold = (float)bloom["threshold"] * Mathf.Pow(2f, post.exposure);
                post.bloomIntensity = (float)bloom["strength"];
            }
            // Under deferred shading Unity's fog leaves everything solid untouched: the scene's haze is laid
            // over the solid things by this, with the Blender haze volume's own numbers.
            var fog = layout["fog"];
            var haze = camGo.AddComponent<OrtheaHaze>();
            haze.shader = Shader.Find("Hidden/Orthea/Haze");
            haze.color = V3(fog["color"]);
            haze.density = V3(fog["density"]);
            haze.height = (float?)fog["height"] ?? haze.height;
            haze.boxMin = V3(fog["box_min"]);
            haze.boxMax = V3(fog["box_max"]);
            // the map that lays it on the ground, its own noise, its forward throw of the moonlight and the glow
            // of the lamps in it
            haze.map = HazeMap(fog["map"]);
            haze.scatter = fog["scatter"] != null ? V3(fog["scatter"]) : haze.density * 2f;
            haze.noise = HazeNoise(fog["noise"]);
            haze.anisotropy = (float?)fog["anisotropy"] ?? 0f;
            HazeLights(haze, (JArray)layout["lights"], (float?)fog["lamp_glow"] ?? 0f);
            showcase.viewCamera = cam;

            // start the follow camera exactly where the Blender camera was
            var pivot = player.transform.position + showcase.lookOffset;
            var e = Quaternion.LookRotation(fwd).eulerAngles;
            showcase.yaw = e.y;
            showcase.pitch = e.x > 180 ? e.x - 360 : e.x;
            showcase.distance = Mathf.Max(showcase.minDistance, Vector3.Dot(pivot - camPos, fwd));
            var rot = Quaternion.Euler(showcase.pitch, showcase.yaw, 0);
            showcase.framingOffset = Quaternion.Inverse(rot) * (camPos + fwd * showcase.distance - pivot);

            // ---- sky
            var sky = new GameObject("SkyDome");
            sky.transform.SetParent(root.transform, false);
            sky.AddComponent<MeshFilter>().sharedMesh = AssetDatabase.LoadAssetAtPath<Mesh>(MeshesDir + "/SkyDome.omesh");
            var skyRenderer = sky.AddComponent<MeshRenderer>();
            skyRenderer.sharedMaterial = materials["SkyDome"];
            skyRenderer.shadowCastingMode = ShadowCastingMode.Off;
            skyRenderer.receiveShadows = false;
            skyRenderer.lightProbeUsage = LightProbeUsage.Off;
            skyRenderer.reflectionProbeUsage = ReflectionProbeUsage.Off;
            showcase.skyDome = sky.transform;
            // the moon keeps its place in the sky wherever the camera goes: the dome follows the camera
            // (AreaShowcase, and HearthfieldFordCapture outside Play), and it follows the dome
            foreach (var bound in skyBound)
            {
                bound.Key.transform.SetParent(sky.transform, false);
                bound.Key.transform.localPosition = bound.Value;
            }
            // the camera sees this dome; the reflection probe sees a dimmer one in the same place, and so do
            // the water and everything else that mirrors the sky
            sky.layer = SkyLayer;
            var mirrorSky = new GameObject("SkyDome (mirrored)") { layer = MirrorLayer };
            mirrorSky.transform.SetParent(sky.transform, false);
            mirrorSky.AddComponent<MeshFilter>().sharedMesh = sky.GetComponent<MeshFilter>().sharedMesh;
            var mirrorRenderer = mirrorSky.AddComponent<MeshRenderer>();
            mirrorRenderer.sharedMaterial = materials["SkyDomeMirror"];
            mirrorRenderer.shadowCastingMode = ShadowCastingMode.Off;
            mirrorRenderer.receiveShadows = false;
            mirrorRenderer.lightProbeUsage = LightProbeUsage.Off;
            mirrorRenderer.reflectionProbeUsage = ReflectionProbeUsage.Off;
            cam.cullingMask &= ~(1 << MirrorLayer);

            // ---- lights
            var lightsGroup = Group("Lights");
            var windowLights = new List<Light>();
            var lanternFollowers = new List<Light>();
            foreach (var l in (JArray)layout["lights"])
            {
                // a lamp that lights only some things, none of which got a layer, would light everything in
                // its beam: it is left out instead (it is a warm touch on a few props in the Blender scene)
                if ((l["only"] as JArray)?.Count > 0 && LinkMask(l["only"]) == 0)
                {
                    Debug.LogWarning("Hearthfield Ford: no layer for what " + (string)l["name"] + " lights, so it is left out.");
                    continue;
                }
                var go = new GameObject((string)l["name"]);
                go.transform.SetParent(lightsGroup, false);
                var light = go.AddComponent<Light>();
                light.color = Linear(l["color"]).gamma;
                light.intensity = (float)l["intensity"];
                light.cullingMask = LampMask(l);
                if ((string)l["kind"] == "directional")
                {
                    light.type = LightType.Directional;
                    go.transform.rotation = Quaternion.LookRotation(V3(l["dir"]));
                    var main = go.name == "Moonlight";
                    light.shadows = main ? LightShadows.Soft : LightShadows.None;
                    light.shadowStrength = 0.85f;
                    light.shadowBias = 0.03f;
                    light.shadowNormalBias = 0.3f;
                }
                else if ((string)l["kind"] == "spot")
                {
                    // A lamp that throws its light one way: a lit window's light, out through its pane over the
                    // snow. The cookie is the shape of the beam: the lamp's cone and how far its light gets in
                    // each direction before it meets something, as measured in the Blender scene.
                    light.type = LightType.Spot;
                    go.transform.position = V3(l["pos"]);
                    go.transform.rotation = Quaternion.LookRotation(V3(l["dir"]));
                    light.spotAngle = (float)l["angle"];
                    light.range = (float)l["range"];
                    light.cookie = Tex((string)l["cookie"]);
                    light.shadows = (bool?)l["shadows"] == true ? LightShadows.Soft : LightShadows.None;
                    light.shadowBias = 0.03f;
                    light.shadowNormalBias = 0.3f;
                    if ((string)l["with"] == "LanternLight") lanternFollowers.Add(light);
                    else windowLights.Add(light);
                }
                else
                {
                    light.type = LightType.Point;
                    go.transform.position = V3(l["pos"]);
                    light.range = (float)l["range"];
                    var shadows = (bool?)l["shadows"] == true;
                    light.shadows = shadows ? LightShadows.Soft : LightShadows.None;
                    light.renderMode = shadows ? LightRenderMode.ForcePixel : LightRenderMode.Auto;
                    if (go.name == "LanternLight") showcase.lantern = light;
                    else windowLights.Add(light);
                }
                light.lightmapBakeType = LightmapBakeType.Realtime;
            }
            showcase.windowLights = windowLights.ToArray();
            showcase.lanternFollowers = lanternFollowers.ToArray();

            // ---- ambient, fog, reflections
            var amb = layout["ambient"];
            RenderSettings.ambientMode = AmbientMode.Trilight;
            // ambient colours are HDR linear values; Unity stores them in gamma space
            RenderSettings.ambientSkyColor = ToGamma(Linear(amb["sky"]));
            RenderSettings.ambientEquatorColor = ToGamma(Linear(amb["equator"]));
            RenderSettings.ambientGroundColor = ToGamma(Linear(amb["ground"]));
            RenderSettings.ambientIntensity = 1f;
            RenderSettings.skybox = null;
            RenderSettings.sun = GameObject.Find("Moonlight")?.GetComponent<Light>();
            CrestRiver.Build(root.transform, riverWater, cam, RenderSettings.sun, layout);
            // Unity's own fog is for what the haze pass does not reach: the water, the mist and the snowfall.
            // It has one thickness for all colours and all heights, so it takes the haze's down on the open
            // water, where most of those things are, and the light the haze scatters, as an average over all
            // directions: its share of the ambient and of the moon's light (whose phase averages 1 / 4 pi).
            RenderSettings.fog = true;
            RenderSettings.fogMode = FogMode.Exponential;
            var fogLight = haze.color + haze.moonLight / (4f * Mathf.PI);
            RenderSettings.fogColor = ToGamma(new Color(fogLight.x, fogLight.y, fogLight.z));
            RenderSettings.fogDensity = (haze.density.x + haze.density.y + haze.density.z) / 3f;
            RenderSettings.defaultReflectionMode = DefaultReflectionMode.Custom;

            var probeGo = new GameObject("Reflection Probe");
            probeGo.transform.SetParent(root.transform, false);
            probeGo.transform.position = new Vector3(4f, 2.5f, 12f);
            var probe = probeGo.AddComponent<ReflectionProbe>();
            probe.mode = ReflectionProbeMode.Realtime;
            probe.refreshMode = ReflectionProbeRefreshMode.OnAwake;
            probe.timeSlicingMode = ReflectionProbeTimeSlicingMode.AllFacesAtOnce;
            probe.size = new Vector3(140f, 60f, 140f);
            probe.resolution = 256;
            probe.hdr = true;
            probe.boxProjection = false;
            probe.farClipPlane = 1400f;
            probe.importance = 1;
            // the probe sees the dimmer sky, and never Crest's clip mesh
            probe.cullingMask &= ~(1 << SkyLayer | 1 << CrestRiver.CrestInputLayer);

            // ---- particles
            var fx = Group("Effects");
            showcase.snowfall = Snowfall(fx, materials["SnowParticle"]).transform;
            var mist = layout["mist"];
            Mist(fx, "River mist", materials["MistParticle"], V3(mist["center"]), V3(mist["size"]), 1f);
            // a thinner mist nearer by, over the pool below the village
            var poolMist = layout["pool_mist"];
            if (poolMist != null)
                Mist(fx, "Pool mist", materials["MistParticle"], V3(poolMist["center"]), V3(poolMist["size"]),
                    (float)poolMist["strength"]);
            var i = 0;
            foreach (var s in (JArray)layout["smoke"])
                Smoke(fx, materials["SmokeParticle"], V3(s["p"]), i++);

            // ---- lighting settings: everything is realtime, nothing to bake
            var lighting = new LightingSettings { name = "HearthfieldFord Lighting", bakedGI = false, realtimeGI = false };
            var lightingPath = Root + "/HearthfieldFordLighting.lighting";
            AssetDatabase.DeleteAsset(lightingPath);
            AssetDatabase.CreateAsset(lighting, lightingPath);
            Lightmapping.lightingSettings = lighting;

            EditorSceneManager.MarkSceneDirty(scene);
            EditorSceneManager.SaveScene(scene, ScenePath);
            AddToBuildSettings();
            Selection.activeGameObject = root;
            Debug.Log("Hearthfield Ford scene built: " + ScenePath + ". Press Play, then walk with WASD.");
        }

        private static void AddToBuildSettings()
        {
            var scenes = EditorBuildSettings.scenes.Where(s => s.path != ScenePath).ToList();
            scenes.Insert(0, new EditorBuildSettingsScene(ScenePath, true));
            EditorBuildSettings.scenes = scenes.ToArray();
        }

        // ------------------------------------------------------------------ particles

        private static ParticleSystem NewSystem(Transform parent, string name, Material material, Vector3 position)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            go.transform.position = position;
            var ps = go.AddComponent<ParticleSystem>();
            var r = go.GetComponent<ParticleSystemRenderer>();
            r.sharedMaterial = material;
            r.shadowCastingMode = ShadowCastingMode.Off;
            r.receiveShadows = false;
            r.sortMode = ParticleSystemSortMode.Distance;
            var main = ps.main;
            main.simulationSpace = ParticleSystemSimulationSpace.World;
            main.playOnAwake = true;
            main.loop = true;
            main.prewarm = true;
            return ps;
        }

        private static ParticleSystem Snowfall(Transform parent, Material material)
        {
            var ps = NewSystem(parent, "Snowfall", material, Vector3.zero);
            var main = ps.main;
            main.startLifetime = 9f;
            main.startSpeed = 0f;
            main.startSize = new ParticleSystem.MinMaxCurve(0.015f, 0.04f);
            main.maxParticles = 9000;
            main.gravityModifier = 0f;
            var emission = ps.emission;
            emission.rateOverTime = 900f;
            var shape = ps.shape;
            shape.shapeType = ParticleSystemShapeType.Box;
            shape.scale = new Vector3(44f, 1f, 44f);
            var vel = ps.velocityOverLifetime;
            vel.enabled = true;
            vel.space = ParticleSystemSimulationSpace.World;
            vel.x = new ParticleSystem.MinMaxCurve(0.15f, 0.45f);
            vel.y = new ParticleSystem.MinMaxCurve(-1.1f, -0.7f);
            vel.z = new ParticleSystem.MinMaxCurve(-0.1f, 0.1f);
            var noise = ps.noise;
            noise.enabled = true;
            noise.strength = 0.35f;
            noise.frequency = 0.4f;
            return ps;
        }

        /// <summary>
        /// Mist drifting in a box over the water. The river mist's box (58 by 22 m) carries 22 puffs a second;
        /// another box gets as many for its area, times strength (how thick its mist is beside the river's).
        /// </summary>
        private static void Mist(Transform parent, string name, Material material, Vector3 center, Vector3 size, float strength)
        {
            // The mist lies low over the water: the Blender volume is thickest at its foot and gone at its
            // top, size.y above. So the puffs are wide and low and stay level, and they start in the lower
            // part of the box. Round puffs as wide as these stood five metres tall and hid the far bank.
            var ps = NewSystem(parent, name, material, center + Vector3.down * (size.y * 0.2f));
            var main = ps.main;
            main.startLifetime = 18f;
            main.startSpeed = 0f;
            main.startSize3D = true;
            main.startSizeX = new ParticleSystem.MinMaxCurve(5f, 11f);
            main.startSizeY = new ParticleSystem.MinMaxCurve(size.y * 0.55f, size.y * 0.85f);
            main.startSizeZ = 1f;
            main.maxParticles = 600;
            var emission = ps.emission;
            emission.rateOverTime = 22f * strength * (size.x * size.z) / (58f * 22f);
            var shape = ps.shape;
            shape.shapeType = ParticleSystemShapeType.Box;
            shape.scale = new Vector3(size.x, size.y * 0.3f, size.z);
            var vel = ps.velocityOverLifetime;
            vel.enabled = true;
            vel.space = ParticleSystemSimulationSpace.World;
            vel.x = new ParticleSystem.MinMaxCurve(0.15f, 0.35f);
            vel.y = new ParticleSystem.MinMaxCurve(0.0f, 0.05f);
            vel.z = new ParticleSystem.MinMaxCurve(-0.25f, -0.1f);
            FadeInOut(ps);
        }

        private static void Smoke(Transform parent, Material material, Vector3 position, int index)
        {
            var ps = NewSystem(parent, "Chimney smoke " + index, material, position);
            var main = ps.main;
            main.startLifetime = new ParticleSystem.MinMaxCurve(7f, 10f);
            main.startSpeed = new ParticleSystem.MinMaxCurve(0.5f, 0.8f);
            main.startSize = new ParticleSystem.MinMaxCurve(0.7f, 1.1f);
            main.startRotation = new ParticleSystem.MinMaxCurve(0f, Mathf.PI * 2f);
            main.maxParticles = 200;
            var emission = ps.emission;
            emission.rateOverTime = 7f;
            var shape = ps.shape;
            shape.shapeType = ParticleSystemShapeType.Cone;
            shape.angle = 6f;
            shape.radius = 0.15f;
            shape.rotation = new Vector3(-90f, 0f, 0f);
            var vel = ps.velocityOverLifetime;
            vel.enabled = true;
            vel.space = ParticleSystemSimulationSpace.World;
            vel.x = new ParticleSystem.MinMaxCurve(0.2f, 0.5f);
            vel.y = new ParticleSystem.MinMaxCurve(0f, 0f);
            vel.z = new ParticleSystem.MinMaxCurve(-0.1f, 0.1f);
            var size = ps.sizeOverLifetime;
            size.enabled = true;
            size.size = new ParticleSystem.MinMaxCurve(1f, AnimationCurve.Linear(0f, 1f, 1f, 4.5f));
            var rot = ps.rotationOverLifetime;
            rot.enabled = true;
            rot.z = new ParticleSystem.MinMaxCurve(-0.3f, 0.3f);
            FadeInOut(ps);
        }

        private static void FadeInOut(ParticleSystem ps)
        {
            var col = ps.colorOverLifetime;
            col.enabled = true;
            var g = new Gradient();
            g.SetKeys(new[] { new GradientColorKey(Color.white, 0f), new GradientColorKey(Color.white, 1f) },
                new[] { new GradientAlphaKey(0f, 0f), new GradientAlphaKey(1f, 0.2f), new GradientAlphaKey(0.8f, 0.6f), new GradientAlphaKey(0f, 1f) });
            col.color = g;
        }
    }

    /// <summary>
    /// Notices when newer exported files arrive while Unity is open (for example after pulling from
    /// GitHub), so the builder can offer to rebuild the scene without waiting for a restart.
    /// </summary>
    internal sealed class HearthfieldFordWatcher : AssetPostprocessor
    {
        private static void OnPostprocessAllAssets(string[] imported, string[] deleted, string[] moved, string[] movedFrom)
        {
            if (System.Array.IndexOf(imported, HearthfieldFordBuilder.LayoutPath) >= 0 ||
                System.Array.IndexOf(imported, HearthfieldFordBuilder.TileShaderPath) >= 0)
                EditorApplication.delayCall += HearthfieldFordBuilder.LayoutChanged;
        }
    }
}
