using System.Collections.Generic;
using System.Net;
using System.Net.Sockets;
using LiteNetLib;
using LiteNetLib.Utils;
using Orthea.Protocol;
using UnityEngine;

namespace Orthea.Client
{
    /// <summary>
    /// Milestone 0 client: connect, walk, attack and watch the shared world.
    /// The server decides everything; the client predicts its own movement with the shared rules
    /// (Orthea.Sim.Movement) and draws what the server lets it see.
    /// </summary>
    public sealed class OrtheaClient : MonoBehaviour, INetEventListener
    {
        private enum State { Menu, Connecting, Playing }

        private State _state = State.Menu;
        private string _host = "127.0.0.1";
        private string _name = "Edda";
        private int _race;
        private string _status = "";

        private NetManager _net;
        private NetPeer _server;
        private readonly NetDataWriter _writer = new NetDataWriter();
        private uint _sequence;

        private string _myId;
        private readonly List<ZoneInfo> _zones = new List<ZoneInfo>();
        private SnapshotMessage _snapshot;
        private readonly Dictionary<string, EntityView> _views = new Dictionary<string, EntityView>();

        private Vector3 _predicted;
        private bool _hasPrediction;
        private Camera _camera;
        private GUIStyle _label;

        private static readonly string[] RaceNames = { "Human", "Troll", "Skeleton" };
        private static readonly string[] PvpNames =
        {
            "Sanctuary: no PvP", "Human versus monster", "Civic law: attacking humans is a crime",
            "Free-for-all", "Loot: one item drops", "Loot: two items drop",
        };

        private sealed class EntityView
        {
            public GameObject Go;
            public Vector3 Target;
            public EntityState State;
        }

        // ---- Unity lifecycle -----------------------------------------------------------------

        private void Awake()
        {
            SetUpAtmosphere();
            _net = new NetManager(this) { AutoRecycle = true, UpdateTime = 15 };
            _net.Start();
        }

        private void OnDestroy() => _net?.Stop();

        private void Update()
        {
            _net.PollEvents();
            if (_state != State.Playing) return;

            float mx = Input.GetAxisRaw("Horizontal");
            float mz = Input.GetAxisRaw("Vertical");
            bool attack = Input.GetKey(KeyCode.Space);

            // Predict locally with the exact rules the server runs.
            if (_hasPrediction)
            {
                float x = _predicted.x, z = _predicted.z;
                Orthea.Sim.Movement.Apply(ref x, ref z, mx, mz, Time.deltaTime, 0, -100, 799.99f, 99.99f);
                _predicted = new Vector3(x, 0, z);
            }

            if (_server != null)
            {
                _writer.Reset();
                new InputMessage { Sequence = ++_sequence, MoveX = mx, MoveZ = mz, Attack = attack }.Write(_writer);
                _server.Send(_writer, DeliveryMethod.Unreliable);
            }

            foreach (var v in _views.Values)
            {
                var goal = v.State.Id == _myId && _hasPrediction ? _predicted : v.Target;
                v.Go.transform.position = Vector3.Lerp(v.Go.transform.position, goal + Vector3.up * Height(v.State.Kind), 12f * Time.deltaTime);
            }

            if (_views.TryGetValue(_myId ?? "", out var me))
            {
                var focus = me.Go.transform.position;
                _camera.transform.position = Vector3.Lerp(_camera.transform.position, focus + new Vector3(0, 16, -18), 5f * Time.deltaTime);
                _camera.transform.LookAt(focus);
            }
        }

        // ---- World presentation ----------------------------------------------------------------

        private void SetUpAtmosphere()
        {
            // A first nod to the dark Nordic winter: low cold light, blue fog, long dusk.
            _camera = Camera.main;
            if (_camera == null)
            {
                _camera = new GameObject("Camera").AddComponent<Camera>();
                _camera.tag = "MainCamera";
            }
            _camera.clearFlags = CameraClearFlags.SolidColor;
            _camera.backgroundColor = new Color(0.10f, 0.12f, 0.17f);
            _camera.farClipPlane = 400f;
            _camera.transform.position = new Vector3(100, 20, -25);

            var sun = new GameObject("Low winter sun").AddComponent<Light>();
            sun.type = LightType.Directional;
            sun.color = new Color(0.75f, 0.80f, 0.95f);
            sun.intensity = 0.7f;
            sun.shadows = LightShadows.Soft;
            sun.transform.rotation = Quaternion.Euler(18f, -35f, 0f);

            RenderSettings.ambientLight = new Color(0.18f, 0.20f, 0.27f);
            RenderSettings.fog = true;
            RenderSettings.fogMode = FogMode.ExponentialSquared;
            RenderSettings.fogColor = _camera.backgroundColor;
            RenderSettings.fogDensity = 0.012f;
        }

        private void BuildZones()
        {
            var colours = new Dictionary<string, Color>
            {
                ["hearthfield-ford"] = new Color(0.78f, 0.80f, 0.84f), // trodden snow
                ["oldroot-edge"] = new Color(0.10f, 0.17f, 0.12f),     // black-green forest floor
                ["blackmere"] = new Color(0.08f, 0.12f, 0.20f),        // dark cold water
                ["rimeback-ridge"] = new Color(0.42f, 0.43f, 0.46f),   // frost-grey stone
            };
            foreach (var z in _zones)
            {
                var ground = GameObject.CreatePrimitive(PrimitiveType.Cube);
                ground.name = "Zone " + z.Name;
                ground.transform.position = new Vector3((z.MinX + z.MaxX) / 2f, -0.5f, (z.MinZ + z.MaxZ) / 2f);
                ground.transform.localScale = new Vector3(z.MaxX - z.MinX, 1f, z.MaxZ - z.MinZ);
                ground.GetComponent<Renderer>().material.color = colours.TryGetValue(z.Id, out var c) ? c : Color.gray;

                // Border stones so zone edges are visible while testing activation.
                var marker = GameObject.CreatePrimitive(PrimitiveType.Cube);
                marker.name = "Border " + z.Name;
                marker.transform.position = new Vector3(z.MinX, 1.5f, 0);
                marker.transform.localScale = new Vector3(0.6f, 3f, z.MaxZ - z.MinZ);
                marker.GetComponent<Renderer>().material.color = new Color(0.25f, 0.22f, 0.20f);
            }
        }

        private void ApplySnapshot(SnapshotMessage snap)
        {
            if (_snapshot != null && snap.Tick < _snapshot.Tick) return; // unreliable delivery can reorder
            _snapshot = snap;
            var seen = new HashSet<string>();
            foreach (var e in snap.Entities)
            {
                seen.Add(e.Id);
                if (!_views.TryGetValue(e.Id, out var view))
                {
                    view = new EntityView { Go = CreateBody(e) };
                    view.Go.transform.position = new Vector3(e.X, Height(e.Kind), e.Z);
                    _views[e.Id] = view;
                }
                view.State = e;
                view.Target = new Vector3(e.X, 0, e.Z);

                if (e.Id == _myId)
                {
                    var server = new Vector3(e.X, 0, e.Z);
                    // Reconcile: trust the server when prediction has drifted (walls, guards, defeat).
                    if (!_hasPrediction || (server - _predicted).sqrMagnitude > 4f) _predicted = server;
                    _hasPrediction = true;
                }
            }
            var gone = new List<string>();
            foreach (var id in _views.Keys) if (!seen.Contains(id)) gone.Add(id);
            foreach (var id in gone) { Destroy(_views[id].Go); _views.Remove(id); }
        }

        private static GameObject CreateBody(EntityState e)
        {
            PrimitiveType shape; Vector3 scale; Color colour;
            switch (e.Kind)
            {
                case EntityKind.Human: shape = PrimitiveType.Capsule; scale = new Vector3(0.8f, 1f, 0.8f); colour = new Color(0.55f, 0.35f, 0.25f); break;
                case EntityKind.Troll: shape = PrimitiveType.Capsule; scale = new Vector3(1.6f, 1.5f, 1.6f); colour = new Color(0.30f, 0.38f, 0.25f); break;
                case EntityKind.Skeleton: shape = PrimitiveType.Capsule; scale = new Vector3(0.6f, 1f, 0.6f); colour = new Color(0.86f, 0.83f, 0.74f); break;
                case EntityKind.Exceptional: shape = PrimitiveType.Cube; scale = new Vector3(2.5f, 2.2f, 4f); colour = new Color(0.20f, 0.18f, 0.22f); break;
                case EntityKind.Deposit: shape = PrimitiveType.Cylinder; scale = new Vector3(3f, 0.8f, 3f); colour = new Color(0.45f, 0.25f, 0.18f); break;
                default: shape = PrimitiveType.Sphere; scale = Vector3.one * 0.9f; colour = new Color(0.55f, 0.52f, 0.48f); break;
            }
            if (e.Label == "fish") { scale = new Vector3(0.6f, 0.3f, 1f); colour = new Color(0.35f, 0.45f, 0.55f); }
            if (e.Label == "wolf") { scale = new Vector3(0.9f, 0.9f, 1.6f); colour = new Color(0.30f, 0.30f, 0.32f); }
            var go = GameObject.CreatePrimitive(shape);
            go.name = e.Label + " " + e.Id;
            go.transform.localScale = scale;
            go.GetComponent<Renderer>().material.color = colour;
            Destroy(go.GetComponent<Collider>());
            return go;
        }

        private static float Height(EntityKind kind) =>
            kind == EntityKind.Troll ? 1.5f : kind == EntityKind.Exceptional ? 1.1f : kind == EntityKind.Deposit ? 0.4f : kind == EntityKind.Creature ? 0.45f : 1f;

        // ---- HUD ------------------------------------------------------------------------------

        private void OnGUI()
        {
            if (_label == null) _label = new GUIStyle(GUI.skin.label) { alignment = TextAnchor.MiddleCenter, fontSize = 12 };

            if (_state != State.Playing)
            {
                GUILayout.BeginArea(new Rect(20, 20, 340, 300), GUI.skin.box);
                GUILayout.Label("New Orthea · Milestone 0");
                GUILayout.Label("Server address"); _host = GUILayout.TextField(_host);
                GUILayout.Label("Character name"); _name = GUILayout.TextField(_name, 24);
                _race = GUILayout.Toolbar(_race, RaceNames);
                GUI.enabled = _state == State.Menu && _name.Trim().Length > 0;
                if (GUILayout.Button("Host a world on this computer and play")) HostAndPlay();
                if (GUILayout.Button("Join the server at the address above")) Connect();
                GUI.enabled = true;
                GUILayout.Label(_status);
                GUILayout.EndArea();
                return;
            }

            // Names over heads.
            foreach (var v in _views.Values)
            {
                if (v.State.Kind == EntityKind.Creature) continue;
                var p = _camera.WorldToScreenPoint(v.Go.transform.position + Vector3.up * 2.2f);
                if (p.z < 0) continue;
                string text = v.State.Kind == EntityKind.Deposit ? v.State.Label : $"{v.State.Label}\n{v.State.Health}/{v.State.MaxHealth}";
                GUI.Label(new Rect(p.x - 90, Screen.height - p.y - 20, 180, 40), text, _label);
            }

            if (_snapshot == null) return;
            var zone = _zones.Find(z => z.Id == _snapshot.MyZoneId);
            GUILayout.BeginArea(new Rect(20, 20, 420, 330), GUI.skin.box);
            GUILayout.Label($"{zone.Name}  ·  {PvpNames[Mathf.Clamp(zone.Pvp, 0, 5)]}");
            if (zone.Settlement == 1) GUILayout.Label("Human-only village: the guards attack monsters.");
            if (zone.Settlement == 2) GUILayout.Label("Monster-only grounds: the guards attack humans.");
            GUILayout.Label($"Health {_snapshot.MyHealth}   ·   Civic offences {_snapshot.MyCivicOffences}");
            double hours = _snapshot.WorldHours;
            GUILayout.Label($"Day {(int)(hours / 24) + 1}, {(int)(hours % 24):00}:{(int)(hours * 60 % 60):00}");
            GUILayout.Label("Fully simulated zones: " + string.Join(", ", _snapshot.ActiveZones));
            GUILayout.Label("WASD or arrows to move · Space to attack");
            foreach (var line in _snapshot.News) GUILayout.Label("· " + line);
            GUILayout.EndArea();
        }

        // ---- Networking -----------------------------------------------------------------------

        private void HostAndPlay()
        {
            // Unity objects must be null-checked with ==, not ??.
            var realm = GetComponent<LocalRealm>();
            if (realm == null) realm = gameObject.AddComponent<LocalRealm>();
            if (!realm.Running && !realm.StartRealm(out var message)) { _status = message; return; }
            _host = "127.0.0.1";
            Connect();
        }

        private void Connect()
        {
            _state = State.Connecting;
            _status = "Connecting…";
            _net.Connect(_host.Trim(), ProtocolInfo.DefaultPort, ProtocolInfo.ConnectionKey);
        }

        public void OnPeerConnected(NetPeer peer)
        {
            _server = peer;
            _writer.Reset();
            new HelloMessage { ProtocolVersion = ProtocolInfo.Version, Name = _name.Trim(), Race = (byte)_race }.Write(_writer);
            peer.Send(_writer, DeliveryMethod.ReliableOrdered);
        }

        public void OnPeerDisconnected(NetPeer peer, DisconnectInfo info)
        {
            _server = null;
            _state = State.Menu;
            _status = "Disconnected: " + info.Reason;
            foreach (var v in _views.Values) Destroy(v.Go);
            _views.Clear();
            _hasPrediction = false;
        }

        public void OnNetworkReceive(NetPeer peer, NetPacketReader reader, byte channel, DeliveryMethod method)
        {
            switch ((MessageType)reader.GetByte())
            {
                case MessageType.Welcome:
                    var welcome = WelcomeMessage.Read(reader);
                    _myId = welcome.CharacterId;
                    if (_zones.Count == 0) { _zones.AddRange(welcome.Zones); BuildZones(); }
                    _state = State.Playing;
                    break;
                case MessageType.Snapshot:
                    if (_state == State.Playing) ApplySnapshot(SnapshotMessage.Read(reader));
                    break;
            }
        }

        public void OnNetworkError(IPEndPoint endPoint, SocketError socketError) => _status = "Network error: " + socketError;
        public void OnNetworkReceiveUnconnected(IPEndPoint remoteEndPoint, NetPacketReader reader, UnconnectedMessageType messageType) { }
        public void OnNetworkLatencyUpdate(NetPeer peer, int latency) { }
        public void OnConnectionRequest(ConnectionRequest request) => request.Reject();
    }
}
