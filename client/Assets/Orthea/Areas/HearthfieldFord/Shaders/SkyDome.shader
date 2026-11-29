// The painted dusk sky on a large sphere around the camera (Hearthfield Ford).
Shader "Orthea/SkyDome"
{
    Properties
    {
        _MainTex ("Sky panorama", 2D) = "black" {}
        _Intensity ("Intensity", Float) = 1.25
    }
    SubShader
    {
        Tags { "Queue" = "Geometry+500" "RenderType" = "Background" "IgnoreProjector" = "True" }
        Cull Off
        ZWrite Off
        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            sampler2D _MainTex;
            float _Intensity;

            struct appdata { float4 vertex : POSITION; float2 uv : TEXCOORD0; };
            struct v2f { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };

            v2f vert (appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                #if defined(UNITY_REVERSED_Z)
                o.pos.z = o.pos.w * 0.000001;   // push to the far plane so nothing is clipped by it
                #else
                o.pos.z = o.pos.w * 0.999999;
                #endif
                o.uv = v.uv;
                return o;
            }

            fixed4 frag (v2f i) : SV_Target
            {
                return fixed4(tex2D(_MainTex, i.uv).rgb * _Intensity, 1);
            }
            ENDCG
        }
    }
}
