using System;
using System.IO;
using Newtonsoft.Json;
using Orthea.Protocol;
using Orthea.Sim;
using Orthea.Sim.Content;
using Orthea.Sim.World;
using UnityEngine;

namespace Orthea.Client
{
    /// <summary>
    /// "Host a world on this computer": runs the same simulation and network host as the
    /// dedicated server inside Unity, so nothing else needs to be installed to play.
    /// The world is saved to a JSON file every 10 seconds and when Play stops.
    /// </summary>
    public sealed class LocalRealm : MonoBehaviour
    {
        private WorldSimulation _sim;
        private RealmHost _host;
        private float _accumulator;
        private float _sinceSave;

        public static string SavePath => Path.Combine(Application.persistentDataPath, "local-world.json");
        public bool Running => _host != null;

        public bool StartRealm(out string message)
        {
            WorldState state = null;
            if (File.Exists(SavePath))
            {
                try { state = JsonConvert.DeserializeObject<WorldState>(File.ReadAllText(SavePath)); }
                catch (Exception e) { Debug.LogWarning("Could not read saved world, starting a new one: " + e.Message); }
            }
            bool loaded = state != null;
            if (state == null) state = FrozenFord.CreateWorld((ulong)DateTime.UtcNow.Ticks);

            _sim = new WorldSimulation(FrozenFord.CreateGraph(), state);
            _host = new RealmHost(_sim, msg => Debug.Log("[realm] " + msg));
            if (!_host.Start(ProtocolInfo.DefaultPort))
            {
                _host = null;
                message = $"Port {ProtocolInfo.DefaultPort} is busy. Is a server already running? Use Join instead.";
                return false;
            }
            message = loaded ? $"Loaded your world (day {state.WorldHours / 24 + 1:0})" : "Created a new world";
            Debug.Log($"[realm] {message}. Saving to {SavePath}");
            return true;
        }

        private void Update()
        {
            if (_host == null) return;
            _host.Poll();
            _accumulator += Time.unscaledDeltaTime;
            int steps = 0;
            while (_accumulator >= WorldSimulation.TickSeconds && steps++ < 5)
            {
                _accumulator -= WorldSimulation.TickSeconds;
                _host.Tick();
            }
            if (steps >= 5) _accumulator = 0; // never spiral after a long editor pause

            _sinceSave += Time.unscaledDeltaTime;
            if (_sinceSave >= 10f) Save();
        }

        private void Save()
        {
            _sinceSave = 0;
            string tmp = SavePath + ".tmp";
            File.WriteAllText(tmp, JsonConvert.SerializeObject(_sim.State));
            if (File.Exists(SavePath)) File.Delete(SavePath);
            File.Move(tmp, SavePath);
        }

        private void OnDestroy()
        {
            if (_host == null) return;
            Save();
            _host.Stop();
            _host = null;
        }
    }
}
