using UnityEngine;

namespace Orthea.Areas
{
    /// <summary>
    /// Distance haze for a camera that renders with deferred shading. Unity's own fog leaves everything
    /// solid untouched there, so this lays the haze over the solid things, before the water, the mist and the
    /// snowfall are drawn (those take Unity's fog in their own shaders). The values are the Blender scene's
    /// haze volume, as the layout file gives them. Add it to an HDR camera that has a depth texture.
    /// </summary>
    [ExecuteAlways, RequireComponent(typeof(Camera))]
    public sealed class OrtheaHaze : MonoBehaviour
    {
        public Shader shader;
        [Tooltip("What the haze glows with: the scene's ambient light, as a linear value before exposure.")]
        public Vector3 color = new Vector3(0.66f, 0.56f, 0.81f);
        [Tooltip("How much the haze dims red, green and blue per metre at its foot.")]
        public Vector3 density = new Vector3(0.0012f, 0.0012f, 0.0017f);
        [Tooltip("The height where the haze is thickest.")]
        public float foot = -5f;
        [Tooltip("The height where the haze ends.")]
        public float top = 55f;
        [Tooltip("The corners of the box the haze fills: there is none outside it.")]
        public Vector3 boxMin = new Vector3(-200f, -5f, 10f);
        public Vector3 boxMax = new Vector3(200f, 55f, 230f);

        private Material _material;
        private Camera _camera;

        private void OnDisable()
        {
            if (_material != null) DestroyImmediate(_material);
            _material = null;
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
            _material.SetVector("_HazeDensity", density);
            _material.SetFloat("_HazeFoot", foot);
            _material.SetFloat("_HazeTop", top);
            _material.SetVector("_HazeBoxMin", boxMin);
            _material.SetVector("_HazeBoxMax", boxMax);
            Graphics.Blit(source, destination, _material);
        }
    }
}
