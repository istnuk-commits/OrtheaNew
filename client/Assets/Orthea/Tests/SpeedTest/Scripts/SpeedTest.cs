using System.Collections.Generic;
using System.Globalization;
using UnityEngine;

namespace Orthea.Tests
{
    /// <summary>
    /// The speed and camera test: walk plain grey land with real slopes at 4, 5 or 6 m/s, with a close or a far
    /// camera, and rate how each pair feels. The answer decides the game's walking speed, and with it how much land
    /// must be built (the design measures the world in walking minutes). The guide is docs/speed-test.md.
    ///
    /// Everything is built in code when Play starts. This is presentation only: no game rules, no server.
    /// The root object is named "Orthea Speed Test", which tells the normal client (OrtheaBootstrap) to stay out.
    /// Keys: W A S D or arrows walk, right mouse looks, 1 2 3 speed, C camera, R back to the start,
    /// F1 to F5 rate the speed, G H J rate the size of the land, Esc help.
    /// </summary>
    public sealed class SpeedTest : MonoBehaviour
    {
        public const string RootName = "Orthea Speed Test";

        private const int PlayerLayer = 2;                  // Unity's built-in "Ignore Raycast" layer
        private const int WorldMask = ~(1 << PlayerLayer);
        private const float Gravity = 20f;
        private const float LookHeight = 1.5f;              // the camera turns round this point above the feet
        private const float LookSensitivity = 3f;

        // the two cameras: metres behind the walker and metres above the feet
        private static readonly float[] CameraBack = { 4f, 9f };
        private static readonly float[] CameraUp = { 1.6f, 3.5f };

        private static readonly string[] EventNames =
            { "100 m post", "250 m post", "500 m post", "1,000 m post", "Red tower", "Back at the start" };
        private static readonly KeyCode[] RatingKeys = { KeyCode.F1, KeyCode.F2, KeyCode.F3, KeyCode.F4, KeyCode.F5 };
        private static readonly CultureInfo Invariant = CultureInfo.InvariantCulture;

        private const string HelpText =
            "<b>How to use this test</b>\n" +
            "W A S D or the arrow keys: walk. To turn, hold the right mouse button and move the mouse, then walk with W so the camera stays behind you.\n" +
            "1, 2, 3: walking speed 4, 5 or 6 metres per second.\n" +
            "C: switch between the close camera (4 m behind you) and the far camera (9 m behind you).\n" +
            "R: back to the start. This also clears the clock and the distance.\n" +
            "F1 to F5: rate the speed you are testing, from 1 (much too slow) to 5 (much too fast).\n" +
            "G, H, J: the land feels too small, about right, or too large.\n" +
            "Esc: hide or show this help.\n\n" +
            "<b>Suggested routine</b>, for each of the six speed and camera pairs:\n" +
            "1. Choose the speed (1, 2, 3) and the camera (C), then press R.\n" +
            "2. Walk the path north to the 500 m post, turn round (right mouse button) and walk back to the start.\n" +
            "3. Turn east (right mouse button) and follow the reddish trail up the hill to the red tower.\n" +
            "4. Rate the speed (F1 to F5) and the land (G, H, J). If you change your mind, rate again: the latest one counts.\n\n" +
            "The grid lines on the ground are 10 m apart, with a stronger line every 100 m.";

        private List<SpeedTestLabel> _labels;
        private SpeedTestRatings _ratings;
        private Transform _player;
        private CharacterController _controller;
        private Camera _camera;
        private Vector3 _start, _tower;

        private int _speed = 1;          // index into SpeedTestRatings.Speeds: 5 m/s
        private int _view = 1;           // index into the cameras: far
        private float _yaw, _pitchOffset, _fall, _pivotY, _shownSpeed;
        private Vector3 _groundNormal = Vector3.up;

        private bool _clockRunning, _speedChanged;
        private float _clock, _walked;
        private readonly float[] _eventTime = new float[6];
        private readonly float[] _eventWalked = new float[6];

        private bool _help = true;
        private string _toast;
        private float _toastUntil;

        private GUIStyle _box, _title, _text, _small, _cell, _button, _wideButton, _world, _toastStyle;
        private Texture2D _boxBackground;

        // ---------------------------------------------------------------- setting up

        private void Awake()
        {
            transform.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
            transform.localScale = Vector3.one;
            _labels = SpeedTestWorld.Build(transform);
            _start = SpeedTestWorld.Start;
            _tower = SpeedTestWorld.Tower;
            MakePlayer();
            MakeCamera();
            _ratings = new SpeedTestRatings(Application.persistentDataPath);
            ResetWalk();
            ShowToast("Click once in the Game view, then walk with W A S D.", 8f);
        }

        private void MakePlayer()
        {
            var go = new GameObject("Walker (1.8 m)") { layer = PlayerLayer };
            go.transform.SetParent(transform, false);
            _player = go.transform;
            _controller = go.AddComponent<CharacterController>();
            _controller.height = 1.8f;
            _controller.radius = 0.35f;
            _controller.center = new Vector3(0f, 0.9f, 0f);
            _controller.slopeLimit = 45f;
            _controller.stepOffset = 0.4f;
            _controller.skinWidth = 0.04f;
            _controller.minMoveDistance = 0f;

            var body = SpeedTestWorld.Shape("Body", SpeedTestWorld.CapsuleMesh, SpeedTestWorld.Lit(new Color(0.95f, 0.55f, 0.15f)),
                _player, new Vector3(0f, 0.9f, 0f), new Vector3(0.7f, 0.9f, 0.7f));
            body.layer = PlayerLayer;
            // a small dark visor, so you can see which way the walker faces
            var visor = SpeedTestWorld.Shape("Visor", SpeedTestWorld.CubeMesh, SpeedTestWorld.Lit(new Color(0.15f, 0.15f, 0.17f)),
                _player, new Vector3(0f, 1.5f, 0.3f), new Vector3(0.4f, 0.12f, 0.15f));
            visor.layer = PlayerLayer;
        }

        private void MakeCamera()
        {
            _camera = Camera.main;
            if (_camera == null)
            {
                var go = new GameObject("Camera") { tag = "MainCamera" };
                go.transform.SetParent(transform, false);
                _camera = go.AddComponent<Camera>();
                go.AddComponent<AudioListener>();
            }
            _camera.fieldOfView = 60f;
            _camera.nearClipPlane = 0.15f;
            _camera.farClipPlane = 4000f;
            _camera.clearFlags = CameraClearFlags.SolidColor;
            _camera.backgroundColor = SpeedTestWorld.SkyColour;
        }

        /// <summary>Back to the start, facing north along the path, with the clock and the distance cleared.</summary>
        private void ResetWalk()
        {
            _controller.enabled = false;
            _player.SetPositionAndRotation(_start + Vector3.up * 0.1f, Quaternion.identity);
            _controller.enabled = true;
            _fall = 0f;
            _yaw = 0f;
            _pitchOffset = 0f;
            _pivotY = _player.position.y + LookHeight;
            _shownSpeed = 0f;
            _clockRunning = false;
            _speedChanged = false;
            _clock = 0f;
            _walked = 0f;
            for (var i = 0; i < _eventTime.Length; i++)
            {
                _eventTime[i] = -1f;
                _eventWalked[i] = 0f;
            }
        }

        // ---------------------------------------------------------------- every frame

        private void Update()
        {
            Keys();
            if (Input.GetMouseButton(1))
            {
                _yaw += Input.GetAxis("Mouse X") * LookSensitivity;
                _pitchOffset = Mathf.Clamp(_pitchOffset - Input.GetAxis("Mouse Y") * LookSensitivity, -40f, 50f);
            }
            Walk(Time.deltaTime);
            Landmarks();
        }

        private void Keys()
        {
            if (Input.GetKeyDown(KeyCode.Alpha1) || Input.GetKeyDown(KeyCode.Keypad1)) SetSpeed(0);
            if (Input.GetKeyDown(KeyCode.Alpha2) || Input.GetKeyDown(KeyCode.Keypad2)) SetSpeed(1);
            if (Input.GetKeyDown(KeyCode.Alpha3) || Input.GetKeyDown(KeyCode.Keypad3)) SetSpeed(2);
            if (Input.GetKeyDown(KeyCode.C))
            {
                _view = 1 - _view;
                _pitchOffset = 0f;
                ShowToast("Camera: " + CameraName() + ", " + Num(CameraBack[_view]) + " m behind and " + Num(CameraUp[_view]) + " m up", 3f);
            }
            if (Input.GetKeyDown(KeyCode.R))
            {
                ResetWalk();
                ShowToast("Back at the start. The clock starts when you walk.", 3f);
            }
            if (Input.GetKeyDown(KeyCode.Escape)) _help = !_help;
            for (var r = 0; r < RatingKeys.Length; r++)
                if (Input.GetKeyDown(RatingKeys[r])) Rate(false, r + 1);
            if (Input.GetKeyDown(KeyCode.G)) Rate(true, 1);
            if (Input.GetKeyDown(KeyCode.H)) Rate(true, 2);
            if (Input.GetKeyDown(KeyCode.J)) Rate(true, 3);
        }

        private void SetSpeed(int index)
        {
            if (index != _speed && _clockRunning) _speedChanged = true;
            _speed = index;
            var mps = SpeedTestRatings.Speeds[index];
            ShowToast("Walking speed: " + mps + " m/s. One minute of walking covers " + Num(mps * 60) + " m.", 3f);
        }

        private void Walk(float dt)
        {
            if (dt <= 0f) return;
            var input = Vector2.ClampMagnitude(new Vector2(Input.GetAxisRaw("Horizontal"), Input.GetAxisRaw("Vertical")), 1f);
            var moving = input.sqrMagnitude > 0.0001f;
            if (moving) _clockRunning = true;      // the clock starts with the first step after a reset
            if (_clockRunning) _clock += dt;

            // the wanted movement on the map, relative to the camera
            var facing = Quaternion.Euler(0f, _yaw, 0f);
            var wish = (facing * Vector3.forward * input.y + facing * Vector3.right * input.x) * SpeedTestRatings.Speeds[_speed];
            var here = _player.position;
            if (Mathf.Abs(here.x + wish.x * dt) > SpeedTestLand.WalkLimit && Mathf.Abs(here.x + wish.x * dt) > Mathf.Abs(here.x)) wish.x = 0f;
            if (Mathf.Abs(here.z + wish.z * dt) > SpeedTestLand.WalkLimit && Mathf.Abs(here.z + wish.z * dt) > Mathf.Abs(here.z)) wish.z = 0f;
            if (wish.sqrMagnitude > 0.0001f)
                _player.rotation = Quaternion.RotateTowards(_player.rotation, Quaternion.LookRotation(wish, Vector3.up), 720f * dt);

            // the slope under the feet
            var onGround = Physics.Raycast(here + Vector3.up * 0.5f, Vector3.down, out var hit, 1.5f, WorldMask, QueryTriggerInteraction.Ignore);
            _groundNormal = onGround ? hit.normal : Vector3.up;

            var velocity = wish;
            if (_controller.isGrounded)
            {
                _fall = 0f;
                // Downhill the walker follows the ground. Uphill the move stays flat and the controller's 0.4 m step
                // offset lifts the walker each frame: the controller (PhysX) turns off its step offset and its grounded
                // flag for any move that points upward, so the move must always point down. Either way the speed over
                // the map (the speed that sets how much land a minute of walking covers) is the chosen one on any slope.
                if (onGround && _groundNormal.y > 0.3f)
                    velocity.y = Mathf.Min(0f, -(_groundNormal.x * wish.x + _groundNormal.z * wish.z) / _groundNormal.y);
                velocity.y -= 2f;   // always downward, and keeps the feet on the ground over crests
            }
            else
            {
                _fall += Gravity * dt;
                velocity.y = -_fall;
            }

            _controller.Move(velocity * dt);
            var moved = _player.position - here;
            var step = new Vector2(moved.x, moved.z).magnitude;
            if (_clockRunning) _walked += step;
            _shownSpeed = Mathf.Lerp(_shownSpeed, step / dt, 1f - Mathf.Exp(-6f * dt));
            if (_player.position.y < -60f) ResetWalk();   // fell out of the world: start again
        }

        /// <summary>Notes the clock and the distance the first time each landmark is reached.</summary>
        private void Landmarks()
        {
            if (!_clockRunning) return;
            var p = _player.position;
            var along = p.z - SpeedTestLand.StartZ;
            var nearPath = Mathf.Abs(p.x - SpeedTestLand.PathX) <= 30f;
            for (var i = 0; i < SpeedTestLand.PostDistances.Length; i++)
                if (_eventTime[i] < 0f && nearPath && along >= SpeedTestLand.PostDistances[i]) Mark(i);
            if (_eventTime[4] < 0f && Flat(p, _tower) <= 14f) Mark(4);
            var beenAway = false;
            for (var i = 0; i < 5; i++) beenAway |= _eventTime[i] >= 0f;
            if (_eventTime[5] < 0f && beenAway && Flat(p, _start) <= 8f) Mark(5);
        }

        private void Mark(int i)
        {
            _eventTime[i] = _clock;
            _eventWalked[i] = _walked;
            ShowToast(EventNames[i] + ": " + Clock(_clock) + ", walked " + Num(_walked) + " m", 4f);
        }

        private static float Flat(Vector3 a, Vector3 b) => new Vector2(a.x - b.x, a.z - b.z).magnitude;

        private void LateUpdate()
        {
            // the camera keeps its place behind and above the walker, and is pulled in if a hill or a wall is in the way
            var back = CameraBack[_view];
            var up = CameraUp[_view] - LookHeight;
            var distance = Mathf.Sqrt(back * back + up * up);
            var pitch = Mathf.Clamp(Mathf.Atan2(up, back) * Mathf.Rad2Deg + _pitchOffset, -30f, 70f);
            var rotation = Quaternion.Euler(pitch, _yaw, 0f);
            var feet = _player.position;
            _pivotY = Mathf.Lerp(_pivotY, feet.y + LookHeight, 1f - Mathf.Exp(-25f * Time.deltaTime));
            var pivot = new Vector3(feet.x, _pivotY, feet.z);
            var wanted = pivot - rotation * Vector3.forward * distance;
            if (Physics.SphereCast(pivot, 0.25f, wanted - pivot, out var hit, distance, WorldMask, QueryTriggerInteraction.Ignore))
                wanted = pivot + (wanted - pivot).normalized * Mathf.Max(0.4f, hit.distance - 0.05f);
            _camera.transform.SetPositionAndRotation(wanted, rotation);
            PlaceLabels();
        }

        private void PlaceLabels()
        {
            var eye = _camera.transform.position;
            var tanHalf = Mathf.Tan(_camera.fieldOfView * 0.5f * Mathf.Deg2Rad);
            var smallest = Mathf.RoundToInt(13f * GuiScale());
            foreach (var l in _labels)
            {
                var distance = Vector3.Distance(eye, l.Position);
                var sp = _camera.WorldToScreenPoint(l.Position);
                l.OnScreen = sp.z > 0.3f && distance <= l.MaxDistance &&
                             sp.x > -300f && sp.x < Screen.width + 300f && sp.y > -100f && sp.y < Screen.height + 100f;
                if (!l.OnScreen) continue;
                l.Screen = new Vector2(sp.x, Screen.height - sp.y);
                // as big as letters of that height would look at that distance, but never too small to read
                var pixels = l.WorldHeight * Screen.height / (2f * Mathf.Max(distance, 0.1f) * tanHalf);
                l.FontSize = Mathf.Clamp(Mathf.RoundToInt(pixels * 0.5f) * 2, smallest, 72);
                l.Behind = Physics.Linecast(eye, l.Position, WorldMask, QueryTriggerInteraction.Ignore);
            }
        }

        // ---------------------------------------------------------------- ratings

        private void Rate(bool land, int answer)
        {
            var ok = _ratings.Record(_speed, _view, land, answer, _walked, _clock);
            var what = land
                ? "the land feels " + SpeedTestRatings.LandAnswers[answer]
                : "speed " + answer + ", " + SpeedTestRatings.SpeedAnswers[answer];
            ShowToast(ok ? "Saved for " + PairName() + ": " + what + "." : _ratings.Error, ok ? 4f : 10f);
        }

        private string PairName() => SpeedTestRatings.Speeds[_speed] + " m/s with the " + CameraName() + " camera";

        private string CameraName() => SpeedTestRatings.Cameras[_view];

        private string ShownPath =>
            Application.platform == RuntimePlatform.WindowsEditor || Application.platform == RuntimePlatform.WindowsPlayer
                ? _ratings.FilePath.Replace('/', '\\')
                : _ratings.FilePath;

        private void OpenFolder()
        {
            try
            {
                var folder = Application.persistentDataPath;
                System.IO.Directory.CreateDirectory(folder);
                // On Windows, open File Explorer directly: a file:// address garbles letters such as "é" in the user name.
                if (Application.platform == RuntimePlatform.WindowsEditor || Application.platform == RuntimePlatform.WindowsPlayer)
                    using (System.Diagnostics.Process.Start("explorer.exe", "\"" + folder.Replace('/', '\\') + "\"")) { }
                else
                    Application.OpenURL(new System.Uri(folder).AbsoluteUri);
            }
            catch (System.Exception e)
            {
                ShowToast("Could not open the folder: " + e.Message, 8f);
            }
        }

        private void ShowToast(string text, float seconds)
        {
            _toast = text;
            _toastUntil = Time.unscaledTime + seconds;
        }

        // ---------------------------------------------------------------- on screen

        private static float GuiScale() => Mathf.Clamp(Mathf.Min(Screen.height / 900f, Screen.width / 1400f), 0.6f, 3f);

        private void OnGUI()
        {
            if (_ratings == null) return;
            MakeStyles();
            GUI.matrix = Matrix4x4.identity;
            if (Event.current.type == EventType.Repaint) WorldLabels();

            var scale = GuiScale();
            GUI.matrix = Matrix4x4.Scale(new Vector3(scale, scale, 1f));
            var width = Screen.width / scale;
            var height = Screen.height / scale;
            StatusPanel(new Rect(12f, 12f, 370f, height - 24f));
            RatingsPanel(new Rect(width - 442f, 12f, 430f, height - 24f));
            Toast(width);
            GUI.matrix = Matrix4x4.identity;
        }

        private void WorldLabels()
        {
            foreach (var l in _labels)
            {
                if (!l.OnScreen) continue;
                _world.fontSize = l.FontSize;
                var content = new GUIContent(l.Text);
                var size = _world.CalcSize(content);
                var rect = new Rect(l.Screen.x - size.x * 0.5f, l.Screen.y - size.y * 0.5f, size.x, size.y);
                var alpha = l.Behind ? 0.45f : 1f;   // dimmer when a hill is in front of it
                GUI.color = new Color(0f, 0f, 0f, 0.65f * alpha);
                GUI.Label(new Rect(rect.x + 2f, rect.y + 2f, rect.width, rect.height), content, _world);
                GUI.color = new Color(l.Color.r, l.Color.g, l.Color.b, alpha);
                GUI.Label(rect, content, _world);
            }
            GUI.color = Color.white;
        }

        private void StatusPanel(Rect area)
        {
            var mps = SpeedTestRatings.Speeds[_speed];
            GUILayout.BeginArea(area);
            GUILayout.BeginVertical(_box);
            GUILayout.Label("<b>Orthea speed and camera test</b>", _title);
            GUILayout.Label("Walking speed: <b>" + mps + " m/s</b>   (keys 1, 2, 3)", _text);
            GUILayout.Label("Camera: <b>" + CameraName() + "</b>, " + Num(CameraBack[_view]) + " m behind, " +
                            Num(CameraUp[_view]) + " m up   (key C)", _text);
            GUILayout.Label("Moving at " + _shownSpeed.ToString("0.0", Invariant) + " m/s over the map. " +
                            "One minute of walking covers " + Num(mps * 60) + " m.", _small);
            GUILayout.Space(8f);
            GUILayout.Label("Walked: <b>" + Num(_walked) + " m</b>        Time: <b>" + Clock(_clock) + "</b>", _text);
            if (!_clockRunning) GUILayout.Label("The clock starts when you start walking.", _small);
            if (_speedChanged)
                GUILayout.Label("<color=#ffcc66>The speed changed during this walk. Press R for a clean time.</color>", _small);
            GUILayout.Space(4f);
            for (var i = 0; i < EventNames.Length; i++)
            {
                GUILayout.BeginHorizontal();
                GUILayout.Label(EventNames[i], _text, GUILayout.Width(140f));
                if (_eventTime[i] >= 0f)
                {
                    GUILayout.Label("<b>" + Clock(_eventTime[i]) + "</b>", _text, GUILayout.Width(70f));
                    GUILayout.Label("walked " + Num(_eventWalked[i]) + " m", _small);
                }
                else
                {
                    GUILayout.Label("-", _text);
                }
                GUILayout.EndHorizontal();
            }
            GUILayout.Space(6f);
            var slope = Vector3.Angle(_groundNormal, Vector3.up);
            var rise = Mathf.Round(_player.position.y - _start.y);
            GUILayout.Label("Ground here: " + slope.ToString("0", Invariant) + " degree slope, " +
                            (rise < 0f ? Num(-rise) + " m below" : Num(rise) + " m above") + " the start.", _small);
            GUILayout.Label("R: back to the start. Esc: " + (_help ? "hide" : "show") + " the help.", _small);
            GUILayout.EndVertical();
            GUILayout.EndArea();
        }

        private void RatingsPanel(Rect area)
        {
            GUILayout.BeginArea(area);
            GUILayout.BeginVertical(_box);
            GUILayout.Label("<b>Your ratings</b>", _title);
            GUILayout.Label("Now testing: <b>" + PairName() + "</b>", _text);
            GUILayout.Space(4f);
            GUILayout.BeginHorizontal();
            GUILayout.Label("", _cell, GUILayout.Width(62f));
            GUILayout.Label("<b>Close camera</b>", _cell, GUILayout.Width(160f));
            GUILayout.Label("<b>Far camera</b>", _cell, GUILayout.Width(160f));
            GUILayout.EndHorizontal();
            for (var s = 0; s < SpeedTestRatings.Speeds.Length; s++)
            {
                GUILayout.BeginHorizontal();
                GUILayout.Label("<b>" + SpeedTestRatings.Speeds[s] + " m/s</b>", _cell, GUILayout.Width(62f));
                for (var c = 0; c < SpeedTestRatings.Cameras.Length; c++)
                    GUILayout.Label(Cell(s, c), _cell, GUILayout.Width(160f));
                GUILayout.EndHorizontal();
            }

            GUILayout.Space(8f);
            GUILayout.Label("How does this speed feel? Press F1 to F5, or click:", _small);
            GUILayout.BeginHorizontal();
            for (var r = 1; r <= 5; r++)
                if (GUILayout.Button("F" + r + "\n" + SpeedTestRatings.SpeedAnswers[r], _button, GUILayout.Width(74f)))
                {
                    Rate(false, r);
                    GUIUtility.ExitGUI();   // the rating may show or hide the error line below: end this pass cleanly
                }
            GUILayout.EndHorizontal();
            GUILayout.Label("How big does the land feel? Press G, H or J, or click:", _small);
            GUILayout.BeginHorizontal();
            for (var a = 1; a <= 3; a++)
                if (GUILayout.Button("GHJ"[a - 1] + "\n" + SpeedTestRatings.LandAnswers[a], _button, GUILayout.Width(100f)))
                {
                    Rate(true, a);
                    GUIUtility.ExitGUI();
                }
            GUILayout.EndHorizontal();

            GUILayout.Space(8f);
            GUILayout.Label("Every rating is saved at once to this file. Please send it when you are done:", _small);
            GUILayout.Label("<b>" + ShownPath + "</b>", _small);
            GUILayout.BeginHorizontal();
            if (GUILayout.Button("Copy the path", _wideButton))
            {
                GUIUtility.systemCopyBuffer = ShownPath;
                ShowToast("The path is copied. You can paste it into the address bar of File Explorer.", 5f);
            }
            if (GUILayout.Button("Open the folder", _wideButton)) OpenFolder();
            GUILayout.EndHorizontal();
            if (_ratings.Error != null) GUILayout.Label("<color=#ff8a80>" + _ratings.Error + "</color>", _small);
            if (_ratings.Earlier > 0)
                GUILayout.Label("The table includes " + _ratings.Earlier + " ratings saved before this session.", _small);
            GUILayout.EndVertical();

            GUILayout.Space(8f);
            if (_help)
            {
                GUILayout.BeginVertical(_box);
                GUILayout.Label(HelpText, _small);
                GUILayout.EndVertical();
            }
            GUILayout.EndArea();
        }

        private string Cell(int s, int c)
        {
            var speed = _ratings.Speed[s, c];
            var land = _ratings.Land[s, c];
            var first = speed > 0 ? speed + ": " + SpeedTestRatings.SpeedAnswers[speed] : "speed: not rated";
            var second = land > 0 ? "land " + SpeedTestRatings.LandAnswers[land] : "land: not rated";
            if (s == _speed && c == _view)
                return "<color=#ffd54a><b>" + first + "</b></color>\n<color=#ffd54a><b>" + second + "</b></color>";
            return first + "\n" + second;
        }

        private void Toast(float width)
        {
            if (_toast == null || Time.unscaledTime > _toastUntil) return;
            const float w = 520f;
            var content = new GUIContent(_toast);
            var h = _toastStyle.CalcHeight(content, w);
            GUI.Label(new Rect((width - w) * 0.5f, 12f, w, h), content, _toastStyle);
        }

        private void MakeStyles()
        {
            if (_box != null) return;
            _boxBackground = new Texture2D(1, 1, TextureFormat.RGBA32, false);
            _boxBackground.SetPixel(0, 0, new Color(0.07f, 0.08f, 0.10f, 0.80f));
            _boxBackground.Apply();
            _box = new GUIStyle(GUI.skin.box) { padding = new RectOffset(12, 12, 10, 10), alignment = TextAnchor.UpperLeft };
            _box.normal.background = _boxBackground;
            _title = Text(16);
            _text = Text(14);
            _small = Text(12);
            _cell = Text(12);
            _cell.wordWrap = false;
            _button = new GUIStyle(GUI.skin.button) { fontSize = 11, wordWrap = true, fixedHeight = 46f };
            _wideButton = new GUIStyle(GUI.skin.button) { fontSize = 12, fixedHeight = 26f };
            _world = new GUIStyle(GUI.skin.label)
            {
                alignment = TextAnchor.MiddleCenter, fontStyle = FontStyle.Bold, wordWrap = false, richText = false,
                clipping = TextClipping.Overflow,
            };
            _world.normal.textColor = Color.white;
            _toastStyle = new GUIStyle(_box) { fontSize = 14, wordWrap = true, richText = true, alignment = TextAnchor.MiddleCenter };
            _toastStyle.normal.textColor = Color.white;
        }

        private static GUIStyle Text(int size)
        {
            var style = new GUIStyle(GUI.skin.label) { fontSize = size, richText = true, wordWrap = true };
            style.normal.textColor = new Color(0.94f, 0.95f, 0.96f);
            return style;
        }

        private static string Num(float value) => value.ToString("N0", Invariant);

        private static string Clock(float seconds)
        {
            var tenths = Mathf.FloorToInt(Mathf.Max(0f, seconds) * 10f);
            return tenths / 600 + ":" + (tenths % 600 / 10).ToString("00", Invariant) + "." + tenths % 10;
        }
    }
}
