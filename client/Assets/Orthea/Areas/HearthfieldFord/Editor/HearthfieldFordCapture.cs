using System.IO;
using Newtonsoft.Json.Linq;
using UnityEditor;
using UnityEngine;

namespace Orthea.Areas.Editor
{
    /// <summary>
    /// Saves a picture of Hearthfield Ford as the game's own camera renders it, so the Unity scene can be laid
    /// next to the Blender render and the reference picture.
    ///
    /// It is most faithful while the game is playing: the water, the snowfall, the smoke and the reflections
    /// are alive then. When the game is not playing it still works, with the particles run forward by hand.
    ///
    /// Menu: Orthea > Capture Hearthfield Ford hero shot.
    /// Unity CLI, with the editor open:
    ///   unity command script eval "return Orthea.Areas.Editor.HearthfieldFordCapture.Capture();"
    /// Without an open editor:
    ///   unity run client -- -executeMethod Orthea.Areas.Editor.HearthfieldFordCapture.CaptureFromCommandLine
    ///   (optional: -captureOut some/file.png -captureWidth 1600 -captureHeight 900)
    /// </summary>
    public static class HearthfieldFordCapture
    {
        /// <summary>Inside the project folder, next to Assets. The folder is not in git.</summary>
        public const string DefaultPath = "Captures/hearthfield_ford.png";

        [MenuItem("Orthea/Capture Hearthfield Ford hero shot", priority = 3)]
        private static void CaptureFromMenu()
        {
            var path = Capture();
            if (path != null) EditorUtility.RevealInFinder(path);
        }

        /// <summary>
        /// Renders the showcase camera to a PNG and returns the file's full path, or null when the scene is not
        /// open. With heroPose the camera stands where the Blender camera stood for the reference shot
        /// (hearthfield_ford.json), wherever the player has walked since; it is put back afterwards.
        /// </summary>
        public static string Capture(string path = DefaultPath, int width = 1600, int height = 900, bool heroPose = true)
        {
            var cam = Camera.main;
            var showcase = cam != null ? cam.GetComponentInParent<AreaShowcase>() : null;
            if (showcase == null)
            {
                Debug.LogWarning("Hearthfield Ford: the showcase scene is not open, so there is nothing to capture. " +
                                 "Choose Orthea > Open Hearthfield Ford scene first.");
                return null;
            }

            var camTransform = cam.transform;
            var oldPosition = camTransform.position;
            var oldRotation = camTransform.rotation;
            var oldFov = cam.fieldOfView;
            if (heroPose && File.Exists(HearthfieldFordBuilder.LayoutPath))
            {
                var data = JObject.Parse(File.ReadAllText(HearthfieldFordBuilder.LayoutPath))["camera"];
                camTransform.SetPositionAndRotation(V3(data["pos"]),
                    Quaternion.LookRotation(V3(data["forward"]).normalized, V3(data["up"])));
                cam.fieldOfView = (float)data["fov"];
            }

            if (!Application.isPlaying)
            {
                // nothing moves while the game is not playing: put the sky and the snowfall where the showcase
                // keeps them, and run every particle system forward so its snow, mist and smoke are in the air
                if (showcase.skyDome != null) showcase.skyDome.position = camTransform.position;
                if (showcase.snowfall != null) showcase.snowfall.position = camTransform.position + Vector3.up * 6f;
                foreach (var ps in showcase.GetComponentsInChildren<ParticleSystem>())
                    ps.Simulate(12f, true, true);
            }

            // a shader that is still compiling in the background would be drawn as a plain cyan stand-in
            var oldAsync = ShaderUtil.allowAsyncCompilation;
            ShaderUtil.allowAsyncCompilation = false;
            var target = RenderTexture.GetTemporary(width, height, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
            var oldTarget = cam.targetTexture;
            var oldActive = RenderTexture.active;
            byte[] png;
            try
            {
                cam.targetTexture = target;
                cam.Render();
                RenderTexture.active = target;
                var picture = new Texture2D(width, height, TextureFormat.RGB24, false);
                picture.ReadPixels(new Rect(0, 0, width, height), 0, 0);
                picture.Apply();
                png = picture.EncodeToPNG();
                Object.DestroyImmediate(picture);
            }
            finally
            {
                cam.targetTexture = oldTarget;
                RenderTexture.active = oldActive;
                RenderTexture.ReleaseTemporary(target);
                ShaderUtil.allowAsyncCompilation = oldAsync;
                camTransform.SetPositionAndRotation(oldPosition, oldRotation);
                cam.fieldOfView = oldFov;
            }

            var full = Path.GetFullPath(path);
            Directory.CreateDirectory(Path.GetDirectoryName(full));
            File.WriteAllBytes(full, png);
            Debug.Log("Hearthfield Ford: saved " + full + " (" + width + " x " + height + ", game " +
                      (Application.isPlaying ? "playing" : "not playing") + ").");
            return full;
        }

        /// <summary>
        /// For a Unity started only to take the picture (see the class comment). Opens the scene, building it
        /// first when this computer has never built it, and ends Unity with an error code when no picture
        /// could be taken.
        /// </summary>
        public static void CaptureFromCommandLine()
        {
            var args = System.Environment.GetCommandLineArgs();
            string Arg(string name, string fallback)
            {
                var i = System.Array.IndexOf(args, name);
                return i >= 0 && i + 1 < args.Length ? args[i + 1] : fallback;
            }

            HearthfieldFordBuilder.Open();
            var path = Capture(Arg("-captureOut", DefaultPath), int.Parse(Arg("-captureWidth", "1600")),
                int.Parse(Arg("-captureHeight", "900")));
            if (path == null) EditorApplication.Exit(1);
        }

        private static Vector3 V3(JToken t) => new Vector3((float)t[0], (float)t[1], (float)t[2]);
    }
}
