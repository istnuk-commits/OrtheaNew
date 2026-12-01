using System.Linq;
using Crest;
using Newtonsoft.Json.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;

namespace Orthea.Areas.Editor
{
    /// <summary>
    /// Replaces the flat river plane with Crest water (Assets/Crest, MIT licence, Wave Harmonic).
    /// Crest normally draws an endless sea, so the surface is clipped away everywhere
    /// except over the river mesh, and the waves are kept small and run downstream.
    /// </summary>
    internal static class CrestRiver
    {
        private const string OceanMaterialPath = "Assets/Crest/Crest/Materials/Ocean.mat";
        private const string IncludeAreaPath = "Assets/Crest/Crest/Materials/OceanInputs/ClipSurfaceIncludeArea.mat";
        private const string RiverMaterialPath = "Assets/Orthea/Areas/HearthfieldFord/Materials/CrestRiver.mat";

        // an unnamed user layer that the cameras never draw: only Crest reads the clip mesh
        internal const int CrestInputLayer = 9;

        public static bool Build(Transform root, GameObject water, Camera camera, Light moon, JObject layout)
        {
            var oceanMaterial = AssetDatabase.LoadAssetAtPath<Material>(OceanMaterialPath);
            var includeArea = AssetDatabase.LoadAssetAtPath<Material>(IncludeAreaPath);
            if (oceanMaterial == null || includeArea == null || water == null)
            {
                Debug.LogWarning("Hearthfield Ford: Crest is missing, keeping the plain river water.");
                return false;
            }

            var bounds = water.GetComponent<MeshRenderer>().bounds;
            var seaLevel = bounds.max.y;

            // ---- the river's look: the Blender water's own colour
            AssetDatabase.DeleteAsset(RiverMaterialPath);
            var material = new Material(oceanMaterial) { name = "CrestRiver" };
            // Crest draws the water's body in this colour without lighting it, so it is the Blender water's
            // colour as the dusk ambient lights it: its tint times the ambient, which the banks and the trees
            // cut down by about a sixth
            var body = BodyColour(layout);
            SetColor(material, "_Diffuse", body.gamma);
            SetColor(material, "_DiffuseGrazing", body.gamma);
            SetColor(material, "_SubSurfaceColour", new Color(0.05f, 0.22f, 0.28f));
            // The Blender water is opaque. Crest's is clear, and through it the snow under the river showed
            // as a milky teal: the river bed now fades out within a few centimetres of water.
            if (material.HasProperty("_DepthFogDensity"))
                material.SetVector("_DepthFogDensity", new Vector4(10f, 8.5f, 7.5f, 1f));
            AssetDatabase.CreateAsset(material, RiverMaterialPath);

            // ---- the water itself
            var go = new GameObject("Crest River");
            go.transform.SetParent(root, false);
            go.transform.position = new Vector3(0f, seaLevel, 0f);
            var ocean = go.AddComponent<OceanRenderer>();
            ocean.ViewCamera = camera;
            ocean._primaryLight = moon;
            var so = new SerializedObject(ocean);
            Set(so, "_material", material);
            Set(so, "_minScale", 4f);
            Set(so, "_maxScale", 128f);
            Set(so, "_createClipSurfaceData", true);
            Set(so, "_defaultClippingState", (int)OceanRenderer.DefaultClippingState.EverythingClipped);
            Set(so, "_createFoamSim", true);
            Set(so, "_createSeaFloorDepthData", true);
            so.ApplyModifiedPropertiesWithoutUndo();

            // ---- clip: only the river mesh keeps its water
            var clip = new GameObject("River Clip Area");
            clip.transform.SetParent(go.transform, true);
            clip.transform.SetPositionAndRotation(water.transform.position, water.transform.rotation);
            clip.transform.localScale = water.transform.lossyScale;
            clip.layer = CrestInputLayer;
            clip.AddComponent<MeshFilter>().sharedMesh = water.GetComponent<MeshFilter>().sharedMesh;
            var clipRenderer = clip.AddComponent<MeshRenderer>();
            clipRenderer.sharedMaterial = includeArea;
            clipRenderer.shadowCastingMode = ShadowCastingMode.Off;
            clipRenderer.receiveShadows = false;
            var clipInput = clip.AddComponent<RegisterClipSurfaceInput>();
            var cso = new SerializedObject(clipInput);
            Set(cso, "_mode", (int)RegisterClipSurfaceInput.Mode.Geometry);
            cso.ApplyModifiedPropertiesWithoutUndo();
            if (camera != null) camera.cullingMask &= ~(1 << CrestInputLayer);

            // ---- small wind-driven waves running downstream
            var waves = new GameObject("River Waves");
            waves.transform.SetParent(go.transform, false);
            var fft = waves.AddComponent<ShapeFFT>();
            fft._overrideGlobalWindSpeed = true;
            fft._windSpeed = 9f;
            fft._overrideGlobalWindDirection = true;
            fft._waveDirectionHeadingAngle = FlowHeading(layout);
            fft._weight = 0.6f;

            // ---- depth of the river bed, for shallow colour, shore foam and calmer edges
            var depth = new GameObject("River Depth Cache");
            depth.transform.SetParent(go.transform, false);
            // Crest's depth cache is a square: it takes one size for both X and Z, and reports an error when
            // the two differ. It covers the layout's river_area (the zone square, where the water is seen from
            // close by) when the layout gives one, otherwise the whole water
            var area = layout["river_area"];
            var centre = area != null
                ? new Vector3((float)area["center"][0], (float)area["center"][1], (float)area["center"][2])
                : bounds.center;
            var side = area != null ? (float)area["size"] : Mathf.Max(bounds.size.x, bounds.size.z) + 10f;
            depth.transform.position = new Vector3(centre.x, seaLevel, centre.z);
            depth.transform.localScale = new Vector3(side, 1f, side);
            var cache = depth.AddComponent<OceanDepthCache>();
            cache._layers = 1; // Default: the terrain and the rocks
            cache._resolution = 1024;
            cache._cameraMaxTerrainHeight = 20f;

            // the old flat plane stays in the scene, hidden, in case Crest is removed later
            water.GetComponent<MeshRenderer>().enabled = false;
            return true;
        }

        /// <summary>The colour of the Blender water ("RiverWater") under the dusk ambient, linear.</summary>
        private static Color BodyColour(JObject layout)
        {
            var water = (layout["materials"] as JArray)?.FirstOrDefault(m => (string)m["name"] == "RiverWater");
            var tint = water?["tint"] as JArray;
            var sky = layout["ambient"]?["sky"] as JArray;
            if (tint == null || sky == null) return new Color(0.0047f, 0.015f, 0.033f);
            return new Color((float)tint[0] * (float)sky[0], (float)tint[1] * (float)sky[1],
                (float)tint[2] * (float)sky[2]) * 0.85f;
        }

        /// <summary>Heading of the river's flow in degrees, measured from +X towards +Z.</summary>
        private static float FlowHeading(JObject layout)
        {
            // the layout lists the river's centre line from upstream to downstream, in Unity axes
            var points = layout["river"] as JArray;
            if (points == null || points.Count < 2) return 0f;
            var a = points[0]["p"];
            var b = points[points.Count - 1]["p"];
            var dx = (float)b[0] - (float)a[0];
            var dz = (float)b[2] - (float)a[2];
            return Mathf.Atan2(dz, dx) * Mathf.Rad2Deg;
        }

        private static void SetColor(Material material, string name, Color color)
        {
            if (material.HasProperty(name)) material.SetColor(name, color);
        }

        private static void Set(SerializedObject so, string name, object value)
        {
            var p = so.FindProperty(name);
            if (p == null)
            {
                Debug.LogWarning($"Hearthfield Ford: Crest field {name} not found");
                return;
            }
            switch (value)
            {
                case bool v: p.boolValue = v; break;
                case int v when p.propertyType == SerializedPropertyType.Enum: p.enumValueIndex = v; break;
                case int v: p.intValue = v; break;
                case float v: p.floatValue = v; break;
                case Object v: p.objectReferenceValue = v; break;
            }
        }
    }
}
