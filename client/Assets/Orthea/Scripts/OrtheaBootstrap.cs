using UnityEngine;

namespace Orthea.Client
{
    /// <summary>
    /// Creates the client in any scene, so the project needs no hand-built scene for Milestone 0.
    /// Press Play in an empty scene and the connection menu appears.
    /// </summary>
    public static class OrtheaBootstrap
    {
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        private static void Create()
        {
            if (Object.FindFirstObjectByType<OrtheaClient>() != null) return;
            // offline art showcases (see Assets/Orthea/Areas) run without the realm client
            if (GameObject.Find("Orthea Showcase") != null) return;
            // so does the speed and camera test (see Assets/Orthea/Tests/SpeedTest)
            if (GameObject.Find("Orthea Speed Test") != null) return;
            var go = new GameObject("Orthea Client");
            Object.DontDestroyOnLoad(go);
            go.AddComponent<OrtheaClient>();
        }
    }
}
