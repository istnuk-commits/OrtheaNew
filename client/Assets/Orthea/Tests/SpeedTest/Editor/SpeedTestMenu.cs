using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace Orthea.Tests.Editor
{
    /// <summary>
    /// Menu: Orthea > Speed and camera test. Opens the test scene, and makes it the first time: an empty scene
    /// with one object named "Orthea Speed Test" that carries the SpeedTest component. Everything else is built
    /// in code when Play starts, so the scene file never needs rebuilding. The guide is docs/speed-test.md.
    /// </summary>
    public static class SpeedTestMenu
    {
        private const string ScenePath = "Assets/Orthea/Tests/SpeedTest/SpeedTest.unity";

        [MenuItem("Orthea/Speed and camera test", priority = 20)]
        public static void Open()
        {
            if (EditorApplication.isPlayingOrWillChangePlaymode)
            {
                EditorUtility.DisplayDialog("Speed and camera test",
                    "Stop Play first (click the Play button again), then choose this menu item again.", "OK");
                return;
            }
            if (!EditorSceneManager.SaveCurrentModifiedScenesIfUserWantsTo()) return;
            if (File.Exists(ScenePath))
            {
                EditorSceneManager.OpenScene(ScenePath, OpenSceneMode.Single);
                return;
            }

            var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
            var root = new GameObject(SpeedTest.RootName);
            root.AddComponent<SpeedTest>();
            Directory.CreateDirectory(Path.GetDirectoryName(ScenePath) ?? "Assets");
            if (!EditorSceneManager.SaveScene(scene, ScenePath))
                EditorUtility.DisplayDialog("Speed and camera test", "Could not save " + ScenePath + ".", "OK");
        }
    }
}
