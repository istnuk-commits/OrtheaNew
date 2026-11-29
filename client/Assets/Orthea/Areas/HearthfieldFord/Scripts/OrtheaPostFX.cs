using UnityEngine;

namespace Orthea.Areas
{
    /// <summary>
    /// Small post-processing stack for the built-in render pipeline: bloom, exposure,
    /// white balance, ACES tonemapping and vignette. Add it to an HDR camera.
    /// </summary>
    [ExecuteAlways, RequireComponent(typeof(Camera))]
    public sealed class OrtheaPostFX : MonoBehaviour
    {
        public Shader shader;
        [Tooltip("Stops of exposure, as in Blender's Color Management panel.")]
        public float exposure = -1.35f;
        public Color whiteBalance = Color.white;
        [Range(0, 3)] public float bloomIntensity = 0.6f;
        public float bloomThreshold = 0.9f;
        [Range(0, 1)] public float bloomKnee = 0.5f;
        [Range(1, 8)] public int bloomIterations = 6;
        [Range(0, 2)] public float vignette = 1.1f;
        [Range(0, 2)] public float saturation = 0.92f;
        public Color lift = new Color(0.012f, 0.014f, 0.03f);

        private Material _material;
        private readonly RenderTexture[] _chain = new RenderTexture[8];

        private void OnDisable()
        {
            if (_material != null) DestroyImmediate(_material);
            _material = null;
        }

        private void OnRenderImage(RenderTexture source, RenderTexture destination)
        {
            if (shader == null) shader = Shader.Find("Hidden/Orthea/PostFX");
            if (shader == null || !shader.isSupported)
            {
                Graphics.Blit(source, destination);
                return;
            }
            if (_material == null) _material = new Material(shader) { hideFlags = HideFlags.HideAndDontSave };

            var m = _material;
            m.SetFloat("_Exposure", Mathf.Pow(2f, exposure));
            m.SetFloat("_Threshold", bloomThreshold);
            m.SetFloat("_Knee", Mathf.Max(0.0001f, bloomThreshold * bloomKnee));
            m.SetFloat("_BloomIntensity", bloomIntensity);
            m.SetVector("_WhiteBalance", new Vector4(whiteBalance.r, whiteBalance.g, whiteBalance.b, 0));
            m.SetFloat("_Vignette", vignette);
            m.SetFloat("_Saturation", saturation);
            m.SetVector("_Lift", new Vector4(lift.r, lift.g, lift.b, 0));

            var w = source.width / 2;
            var h = source.height / 2;
            var format = RenderTextureFormat.DefaultHDR;
            var count = 0;
            var current = _chain[0] = RenderTexture.GetTemporary(w, h, 0, format);
            Graphics.Blit(source, current, m, 0);
            count = 1;
            for (; count < bloomIterations; count++)
            {
                w /= 2;
                h /= 2;
                if (w < 2 || h < 2) break;
                _chain[count] = RenderTexture.GetTemporary(w, h, 0, format);
                Graphics.Blit(current, _chain[count], m, 1);
                current = _chain[count];
            }
            for (var i = count - 2; i >= 0; i--)
            {
                Graphics.Blit(current, _chain[i], m, 2);
                current = _chain[i];
            }
            m.SetTexture("_BloomTex", current);
            Graphics.Blit(source, destination, m, 3);
            for (var i = 0; i < count; i++)
            {
                RenderTexture.ReleaseTemporary(_chain[i]);
                _chain[i] = null;
            }
        }
    }
}
