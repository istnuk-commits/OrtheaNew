using UnityEngine;

namespace Orthea.Areas
{
    /// <summary>
    /// Lets you walk around a showcase area offline: WASD to walk, Shift to run,
    /// hold the right mouse button to look around, mouse wheel to zoom.
    /// This is presentation only. It has no game rules and never talks to the realm server.
    /// The root object is named "Orthea Showcase" so the normal client stays out of this scene.
    /// </summary>
    public sealed class AreaShowcase : MonoBehaviour
    {
        public const string RootName = "Orthea Showcase";

        [Header("Wiring (filled in by the scene builder)")]
        public Transform player;
        public Camera viewCamera;
        public Light lantern;
        [Tooltip("The spot lights that carry the lantern's light out over the snow. They flicker with it.")]
        public Light[] lanternFollowers;
        public Light[] windowLights;
        public Transform skyDome;
        public Transform snowfall;
        public Material water;

        [Header("Walking")]
        public float walkSpeed = 1.8f;
        public float runSpeed = 4.2f;
        public float turnSpeed = 540f;
        public float gravity = 18f;

        [Header("Camera")]
        public Vector3 lookOffset = new Vector3(0, 1.45f, 0);
        [Tooltip("Shifts the view sideways/up in camera space, so the wanderer stays left of centre as in the reference shot.")]
        public Vector3 framingOffset;
        public float distance = 5f;
        public float minDistance = 1.8f;
        public float maxDistance = 14f;
        public float yaw;
        public float pitch = 12f;
        public float lookSensitivity = 3f;
        [Tooltip("What the camera keeps out of: everything but the trees' trunks and the Ignore Raycast layer (the walls round the deep water), which it passes through (the scene builder sets it).")]
        public LayerMask cameraBlockers = Physics.DefaultRaycastLayers;

        private CharacterController _controller;
        private float _verticalSpeed;
        private float _lanternBase;
        private float[] _followerBase;
        private float[] _windowBase;
        private Vector2 _waterOffset;

        private void Start()
        {
            if (player != null)
            {
                _controller = player.GetComponent<CharacterController>();
            }
            if (lantern != null) _lanternBase = lantern.intensity;
            if (lanternFollowers != null)
            {
                _followerBase = new float[lanternFollowers.Length];
                for (var i = 0; i < lanternFollowers.Length; i++)
                    _followerBase[i] = lanternFollowers[i] != null ? lanternFollowers[i].intensity : 0f;
            }
            if (windowLights != null)
            {
                _windowBase = new float[windowLights.Length];
                for (var i = 0; i < windowLights.Length; i++)
                    _windowBase[i] = windowLights[i] != null ? windowLights[i].intensity : 0f;
            }
        }

        private void Update()
        {
            Walk();
            Flicker();
            if (water != null)
            {
                _waterOffset += new Vector2(0.004f, 0.011f) * Time.deltaTime;
                water.SetTextureOffset("_BumpMap", _waterOffset);
                water.SetTextureOffset("_DetailNormalMap", -_waterOffset * 1.7f);
            }
        }

        private void LateUpdate()
        {
            FollowCamera();
            var cam = viewCamera != null ? viewCamera.transform.position : Vector3.zero;
            if (skyDome != null) skyDome.position = cam;
            if (snowfall != null) snowfall.position = cam + Vector3.up * 6f;
        }

        private void Walk()
        {
            if (player == null || viewCamera == null) return;
            var input = new Vector2(Input.GetAxisRaw("Horizontal"), Input.GetAxisRaw("Vertical"));
            input = Vector2.ClampMagnitude(input, 1f);
            var forward = Quaternion.Euler(0, yaw, 0) * Vector3.forward;
            var right = Quaternion.Euler(0, yaw, 0) * Vector3.right;
            var move = (forward * input.y + right * input.x) * (Input.GetKey(KeyCode.LeftShift) ? runSpeed : walkSpeed);
            if (move.sqrMagnitude > 0.001f)
            {
                var target = Quaternion.LookRotation(move, Vector3.up);
                player.rotation = Quaternion.RotateTowards(player.rotation, target, turnSpeed * Time.deltaTime);
            }
            if (_controller != null)
            {
                _verticalSpeed = _controller.isGrounded ? -1f : _verticalSpeed - gravity * Time.deltaTime;
                _controller.Move((move + Vector3.up * _verticalSpeed) * Time.deltaTime);
            }
            else
            {
                player.position += move * Time.deltaTime;
            }
        }

        private void FollowCamera()
        {
            if (player == null || viewCamera == null) return;
            if (Input.GetMouseButton(1))
            {
                yaw += Input.GetAxis("Mouse X") * lookSensitivity;
                pitch = Mathf.Clamp(pitch - Input.GetAxis("Mouse Y") * lookSensitivity, -10f, 70f);
            }
            distance = Mathf.Clamp(distance - Input.mouseScrollDelta.y * 0.6f, minDistance, maxDistance);
            var rotation = Quaternion.Euler(pitch, yaw, 0);
            var pivot = player.position + lookOffset + rotation * framingOffset;
            var wanted = pivot - rotation * Vector3.forward * distance;
            // keep the camera out of hills and walls; it passes through the trees' trunks and through what is on
            // Ignore Raycast, the walls round the deep water that only stop the player (cameraBlockers)
            if (Physics.SphereCast(pivot, 0.25f, wanted - pivot, out var hit, distance, cameraBlockers, QueryTriggerInteraction.Ignore)
                && hit.transform != player)
            {
                wanted = pivot + (wanted - pivot).normalized * Mathf.Max(0.5f, hit.distance - 0.1f);
            }
            viewCamera.transform.SetPositionAndRotation(wanted, rotation);
        }

        private void Flicker()
        {
            var t = Time.time;
            if (lantern != null)
            {
                var n = Mathf.PerlinNoise(t * 5.3f, 0.37f) * 0.6f + Mathf.PerlinNoise(t * 17f, 3.1f) * 0.4f;
                var flame = 0.82f + 0.3f * n;
                lantern.intensity = _lanternBase * flame;
                if (_followerBase != null)
                {
                    for (var i = 0; i < lanternFollowers.Length; i++)
                        if (lanternFollowers[i] != null) lanternFollowers[i].intensity = _followerBase[i] * flame;
                }
            }
            if (windowLights == null) return;
            for (var i = 0; i < windowLights.Length; i++)
            {
                if (windowLights[i] == null) continue;
                var n = Mathf.PerlinNoise(t * 1.7f, i * 7.13f);
                windowLights[i].intensity = _windowBase[i] * (0.9f + 0.18f * n);
            }
        }
    }
}
