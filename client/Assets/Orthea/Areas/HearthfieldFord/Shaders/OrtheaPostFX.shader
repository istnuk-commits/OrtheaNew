// Bloom, exposure and white level for the Hearthfield Ford showcase: the same grade as the Blender render
// ("Standard" view, an exposure and a white level; see art/hearthfield-ford/grade.py), plus an optional look.
// Driven by Scripts/OrtheaPostFX.cs on the camera (built-in render pipeline, OnRenderImage).
Shader "Hidden/Orthea/PostFX"
{
    Properties { _MainTex ("Source", 2D) = "black" {} }

    CGINCLUDE
    #include "UnityCG.cginc"

    sampler2D _MainTex;
    float4 _MainTex_TexelSize;
    sampler2D _BloomTex;
    float _Threshold;
    float _Knee;
    float _BloomIntensity;
    float _Exposure;
    float3 _WhiteBalance;
    float _Vignette;
    float _Saturation;
    float3 _Lift;

    struct v2f { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };

    v2f vert (appdata_img v)
    {
        v2f o;
        o.pos = UnityObjectToClipPos(v.vertex);
        o.uv = v.texcoord;
        return o;
    }

    half3 Box4 (float2 uv, float d)
    {
        float4 o = _MainTex_TexelSize.xyxy * float4(-d, -d, d, d);
        half3 s = tex2D(_MainTex, uv + o.xy).rgb + tex2D(_MainTex, uv + o.zy).rgb
                + tex2D(_MainTex, uv + o.xw).rgb + tex2D(_MainTex, uv + o.zw).rgb;
        return s * 0.25;
    }

    half4 FragPrefilter (v2f i) : SV_Target
    {
        half3 c = Box4(i.uv, 1) * _Exposure;
        half br = max(c.r, max(c.g, c.b));
        half rq = clamp(br - _Threshold + _Knee, 0, 2 * _Knee);
        rq = rq * rq / (4 * _Knee + 1e-5);
        half w = max(rq, br - _Threshold) / max(br, 1e-5);
        return half4(c * w, 1);
    }

    half4 FragDown (v2f i) : SV_Target { return half4(Box4(i.uv, 1), 1); }
    half4 FragUp (v2f i) : SV_Target { return half4(Box4(i.uv, 0.5), 1); }

    half4 FragComposite (v2f i) : SV_Target
    {
        half3 c = tex2D(_MainTex, i.uv).rgb * _Exposure;
        c += tex2D(_BloomTex, i.uv).rgb * _BloomIntensity;
        // Scale to the white level and clip, as Blender's "Standard" view does. No film curve: the scene's
        // lights were balanced against exactly this, and a film curve darkens the dusk's shadows and
        // washes out the lamp-lit snow.
        c = saturate(c * _WhiteBalance);
        half l = dot(c, half3(0.2126, 0.7152, 0.0722));
        c = lerp(l.xxx, c, _Saturation);
        c = c + _Lift * (1 - c);
        float2 d = i.uv - 0.5;
        c *= saturate(1 - dot(d, d) * _Vignette);
        // tiny dither against banding in the dark sky gradient
        c += (frac(sin(dot(i.uv * _ScreenParams.xy, float2(12.9898, 78.233))) * 43758.5453) - 0.5) / 255.0;
        return half4(c, 1);
    }
    ENDCG

    SubShader
    {
        Cull Off ZWrite Off ZTest Always
        Pass { CGPROGRAM
            #pragma vertex vert
            #pragma fragment FragPrefilter
            ENDCG }
        Pass { CGPROGRAM
            #pragma vertex vert
            #pragma fragment FragDown
            ENDCG }
        Pass { Blend One One
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment FragUp
            ENDCG }
        Pass { CGPROGRAM
            #pragma vertex vert
            #pragma fragment FragComposite
            ENDCG }
    }
}
