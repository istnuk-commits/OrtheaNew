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
        private const int CrestInputLayer = 9;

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

            // ---- the river's look: dark teal-navy, as in the reference shot
            AssetDatabase.DeleteAsset(RiverMaterialPath);
            var material = new Material(oceanMaterial) { name = "CrestRiver" };
            SetColor(material, "_Diffuse", new Color(0.02f, 0.05f, 0.09f));
            SetColor(material, "_DiffuseGrazing", new Color(0.03f, 0.06f, 0.1f));
            SetColor(material, "_SubSurfaceColour", new Color(0.05f, 0.22f, 0.28f));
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
            depth.transform.position = new Vector3(bounds.center.x, seaLevel, bounds.center.z);
            // Crest's depth cache is a square: it takes one size for both X and Z, and reports an error when
            // the two differ
            var side = Mathf.Max(bounds.size.x, bounds.size.z) + 10f;
            depth.transform.localScale = new Vector3(side, 1f, side);
            var cache = depth.AddComponent<OceanDepthCache>();
            cache._layers = 1; // Default: the terrain and the rocks
            cache._resolution = 1024;
            cache._cameraMaxTerrainHeight = 20f;

            // the old flat plane stays in the scene, hidden, in case Crest is removed later
            water.GetComponent<MeshRenderer>().enabled = false;
            return true;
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
