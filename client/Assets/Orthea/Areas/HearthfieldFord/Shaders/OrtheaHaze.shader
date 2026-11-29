// Distance haze over everything solid, for a camera that renders with deferred shading (Hearthfield Ford).
// Driven by Scripts/OrtheaHaze.cs. It follows the haze volume of the Blender scene: the haze scatters the
// dusk ambient and swallows nothing, it is thickest at its foot and thins out evenly up to its top, and it
// dims blue a little more than red.
Shader "Hidden/Orthea/Haze"
{
    Properties { _MainTex ("Source", 2D) = "black" {} }

    SubShader
    {
        Cull Off ZWrite Off ZTest Always
        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            sampler2D _MainTex;
            float4 _MainTex_TexelSize;
            UNITY_DECLARE_DEPTH_TEXTURE(_CameraDepthTexture);
            float4x4 _HazeViewToWorld;
            float2 _HazeTanHalfFov;     // x: half the picture's width at one metre, y: half its height
            float3 _HazeColor;
            float3 _HazeDensity;        // per metre at the foot, for red, green and blue
            float _HazeFoot;
            float _HazeTop;

            struct v2f
            {
                float4 pos : SV_POSITION;
                float2 uv : TEXCOORD0;
                float2 uvDepth : TEXCOORD1;
                float3 viewRay : TEXCOORD2;     // to the point one metre in front of the camera
            };

            v2f vert (appdata_img v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = v.texcoord;
                o.uvDepth = v.texcoord;
                #if UNITY_UV_STARTS_AT_TOP
                if (_MainTex_TexelSize.y < 0) o.uvDepth.y = 1 - o.uvDepth.y;
                #endif
                // Unity's view space looks down its negative Z axis
                o.viewRay = float3((o.uvDepth * 2 - 1) * _HazeTanHalfFov, -1);
                return o;
            }

            // The haze is at full thickness at its foot and below, and thins out evenly to nothing at its top.
            // This is that thickness summed from the foot up to a height, so the mean along a ray is the
            // difference between its two ends, divided by the height the ray climbs.
            float ThicknessUpTo (float height)
            {
                float span = max(_HazeTop - _HazeFoot, 0.01);
                float above = height - _HazeFoot;
                float inside = clamp(above, 0, span);
                return min(above, 0) + inside - inside * inside / (2 * span);
            }

            half4 frag (v2f i) : SV_Target
            {
                half4 c = tex2D(_MainTex, i.uv);
                float raw = SAMPLE_DEPTH_TEXTURE(_CameraDepthTexture, i.uvDepth);
                // nothing solid here: the painted sky, which has its haze painted in
                if (Linear01Depth(raw) > 0.9999) return c;
                float depth = LinearEyeDepth(raw);
                float3 ray = mul((float3x3)_HazeViewToWorld, i.viewRay);
                float from = _WorldSpaceCameraPos.y;
                float to = from + ray.y * depth;
                float climb = to - from;
                float thickness = abs(climb) > 0.01
                    ? (ThicknessUpTo(to) - ThicknessUpTo(from)) / climb
                    : saturate((_HazeTop - from) / max(_HazeTop - _HazeFoot, 0.01));
                float3 seen = exp(-_HazeDensity * (thickness * depth * length(i.viewRay)));
                c.rgb = lerp(_HazeColor, c.rgb, seen);
                return c;
            }
            ENDCG
        }
    }
}
