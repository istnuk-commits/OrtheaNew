using UnityEngine;

namespace Orthea.Areas
{
    /// <summary>
    /// Distance haze for a camera that renders with deferred shading. Unity's own fog leaves everything
    /// solid untouched there, so this lays the haze over the solid things, before the water, the mist and the
    /// snowfall are drawn (those take Unity's fog in their own shaders). The values are the Blender scene's
    /// haze volume, as the layout file gives them: its box, its fade with height, its noise, the light it
    /// scatters and the lamps that light it. Add it to an HDR camera that has a depth texture.
    /// </summary>
    [ExecuteAlways, RequireComponent(typeof(Camera))]
    public sealed class OrtheaHaze : MonoBehaviour
    {
        public const int MaxLamps = 32;

        public Shader shader;
        [Tooltip("The light the haze scatters from the ambient, as a linear value before exposure.")]
        public Vector3 color = new Vector3(0.35f, 0.29f, 0.4f);
        [Tooltip("How much the haze dims red, green and blue per metre at its foot, where its noise is 1.")]
        public Vector3 scatter = new Vector3(0.0045f * 0.55f, 0.0045f * 0.55f, 0.0045f * 0.75f);
        [Tooltip("How much the haze dims per metre on average (Unity's own fog uses it).")]
        public Vector3 density = new Vector3(0.0012f, 0.0012f, 0.0017f);
        [Tooltip("The height where the haze is thickest.")]
        public float foot = -5f;
        [Tooltip("The height where the haze ends.")]
        public float top = 55f;
        [Tooltip("The corners of the box the haze fills: there is none outside it.")]
        public Vector3 boxMin = new Vector3(-200f, -5f, 10f);
        public Vector3 boxMax = new Vector3(200f, 55f, 230f);
        [Tooltip("The noise that breaks the haze up, over its box (one channel, 0 to 1). Without one it is even, at one half.")]
        public Texture3D noise;
        [Range(4, 64), Tooltip("Steps along each ray through the noise.")]
        public int steps = 32;
        [Range(-0.95f, 0.95f), Tooltip("How much the haze throws light forwards (Henyey-Greenstein).")]
        public float anisotropy = 0.3f;
        [Tooltip("The moon's irradiance on the haze: its colour times its strength, linear.")]
        public Vector3 moonLight = Vector3.zero;
        [Tooltip("The way the moonlight travels.")]
        public Vector3 moonDirection = Vector3.down;
        [Tooltip("Lamps that light the haze around them: their positions.")]
        public Vector4[] lampPositions = new Vector4[0];
        [Tooltip("For each lamp, its glow in the haze: power and colour, over 16 pi squared.")]
        public Vector4[] lampColors = new Vector4[0];
        [Tooltip("Whether the haze thins across the hero view, as in the Blender scene: thick over the pool on the left, thin in front of the forest behind the village.")]
        public bool thins;
        [Tooltip("The hero camera's place and the way it looks and its right: the thinning goes by where a point shows in its picture.")]
        public Vector3 thinEye;
        public Vector3 thinForward = Vector3.forward;
        public Vector3 thinRight = Vector3.right;
        [Tooltip("Where the thinning starts and ends, as the tangent of a point's angle right of the hero view, and the share of the haze left beyond its end.")]
        public Vector3 thinning = new Vector3(-0.15f, 0.045f, 0.27f);

        private Material _material;
        private Camera _camera;
        private Texture3D _evenNoise;
        private readonly Vector4[] _positions = new Vector4[MaxLamps];
        private readonly Vector4[] _colors = new Vector4[MaxLamps];

        private void OnDisable()
        {
            if (_material != null) DestroyImmediate(_material);
            if (_evenNoise != null) DestroyImmediate(_evenNoise);
            _material = null;
            _evenNoise = null;
        }

        private Texture3D EvenNoise()
        {
            if (_evenNoise != null) return _evenNoise;
            _evenNoise = new Texture3D(1, 1, 1, TextureFormat.R8, false) { hideFlags = HideFlags.HideAndDontSave };
            _evenNoise.SetPixelData(new byte[] { 128 }, 0);
            _evenNoise.Apply(false, true);
            return _evenNoise;
        }

        [ImageEffectOpaque]
        private void OnRenderImage(RenderTexture source, RenderTexture destination)
        {
            if (shader == null) shader = Shader.Find("Hidden/Orthea/Haze");
            if (_camera == null) _camera = GetComponent<Camera>();
            if (shader == null || !shader.isSupported || _camera.orthographic)
            {
                Graphics.Blit(source, destination);
                return;
            }
            if (_material == null) _material = new Material(shader) { hideFlags = HideFlags.HideAndDontSave };

            var tan = Mathf.Tan(_camera.fieldOfView * 0.5f * Mathf.Deg2Rad);
            _material.SetMatrix("_HazeViewToWorld", _camera.cameraToWorldMatrix);
            _material.SetVector("_HazeTanHalfFov", new Vector4(tan * _camera.aspect, tan, 0, 0));
            _material.SetVector("_HazeColor", color);
            _material.SetVector("_HazeScatter", noise != null ? scatter : density * 2f);
            _material.SetFloat("_HazeFoot", foot);
            _material.SetFloat("_HazeTop", top);
            _material.SetVector("_HazeBoxMin", boxMin);
            _material.SetVector("_HazeBoxMax", boxMax);
            _material.SetTexture("_HazeNoise", noise != null ? noise : EvenNoise());
            _material.SetFloat("_HazeSteps", noise != null ? steps : 8);
            _material.SetFloat("_HazeAnisotropy", anisotropy);
            _material.SetVector("_HazeMoonLight", moonLight);
            _material.SetVector("_HazeMoonDirection", moonDirection.sqrMagnitude > 0 ? moonDirection.normalized : Vector3.down);
            var count = Mathf.Min(MaxLamps, Mathf.Min(lampPositions?.Length ?? 0, lampColors?.Length ?? 0));
            for (var i = 0; i < MaxLamps; i++)
            {
                _positions[i] = i < count ? lampPositions[i] : Vector4.zero;
                _colors[i] = i < count ? lampColors[i] : Vector4.zero;
            }
            _material.SetVector("_HazeThinEye", thinEye);
            _material.SetVector("_HazeThinForward", thinForward.normalized);
            _material.SetVector("_HazeThinRight", thinRight.normalized);
            _material.SetVector("_HazeThin", new Vector4(thinning.x, thinning.y, thinning.z, thins ? 1f : 0f));
            _material.SetFloat("_HazeLampCount", count);
            _material.SetVectorArray("_HazeLampPositions", _positions);
            _material.SetVectorArray("_HazeLampColors", _colors);
            Graphics.Blit(source, destination, _material);
        }
    }
}
