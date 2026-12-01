// Distance haze over everything solid, for a camera that renders with deferred shading (Hearthfield Ford).
// Driven by Scripts/OrtheaHaze.cs. It follows the haze volume of the Blender scene: a box in which the haze
// swallows nothing it does not scatter, is thickest at its foot and thins out evenly up to its top, is broken
// up by a noise (Blender's own, sampled into a 3D texture) and dims blue a little more than red. Outside the
// box there is none. The light it scatters is its share of the dusk ambient, the moon's light, which it throws
// mostly forwards, and the glow of the lamps around it. Like the Blender haze it thins across the hero view, from the
// pool on the left to the forest behind the village, which stays dark and clear.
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
            #pragma target 3.5
            #include "UnityCG.cginc"

            #define MAX_LAMPS 32

            sampler2D _MainTex;
            float4 _MainTex_TexelSize;
            UNITY_DECLARE_DEPTH_TEXTURE(_CameraDepthTexture);
            sampler3D _HazeNoise;
            float4x4 _HazeViewToWorld;
            float2 _HazeTanHalfFov;     // x: half the picture's width at one metre, y: half its height
            float3 _HazeColor;          // the share of the ambient light the haze scatters
            float3 _HazeScatter;        // per metre at the foot where the noise is 1, for red, green and blue
            float _HazeFoot;
            float _HazeTop;
            float3 _HazeBoxMin;
            float3 _HazeBoxMax;
            float _HazeSteps;
            float _HazeAnisotropy;
            float3 _HazeMoonLight;      // the moon's irradiance (colour times strength)
            float3 _HazeMoonDirection;  // the way the moonlight travels
            float3 _HazeThinEye;        // the hero camera's place, and the way it looks and its right
            float3 _HazeThinForward;
            float3 _HazeThinRight;
            float4 _HazeThin;           // where the thinning starts and ends (tangents right of the view), what is left, on
            float _HazeLampCount;
            float4 _HazeLampPositions[MAX_LAMPS];
            float4 _HazeLampColors[MAX_LAMPS];   // power and colour, over 16 pi^2, for the haze's glow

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

            // The share of the haze left at a point, by where it shows in the hero camera's picture: all of it on
            // the left, over the pool, and less to the right, in front of the forest behind the village. Behind
            // the hero camera it goes by the side the point lies on.
            float Thinning (float3 p)
            {
                if (_HazeThin.w < 0.5) return 1;
                float3 rel = p - _HazeThinEye;
                float ahead = dot(rel, _HazeThinForward);
                float across = dot(rel, _HazeThinRight);
                float t = ahead > 1e-4 ? across / ahead : (across > 0 ? 1e4 : -1e4);
                return lerp(1, _HazeThin.z, smoothstep(_HazeThin.x, _HazeThin.y, t));
            }

            // How thick the haze is at a point, from 0 to 1: full at its foot and below, thinning out evenly to
            // nothing at its top, times the noise and the thinning across the hero view. Nothing outside the box.
            float Thickness (float3 p)
            {
                float3 box = (p - _HazeBoxMin) / (_HazeBoxMax - _HazeBoxMin);
                if (any(box < 0) || any(box > 1)) return 0;
                float fade = saturate((_HazeTop - p.y) / max(_HazeTop - _HazeFoot, 0.01));
                return fade * tex3Dlod(_HazeNoise, float4(box, 0)).r * Thinning(p);
            }

            // Henyey-Greenstein: how much of the light travelling one way the haze sends off at an angle
            float Phase (float cosAngle, float g)
            {
                float d = 1 + g * g - 2 * g * cosAngle;
                return (1 - g * g) / (4 * UNITY_PI * d * sqrt(d));
            }

            // a per-pixel offset for the steps, so that they leave no bands
            float Jitter (float2 pixel)
            {
                return frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
            }

            half4 frag (v2f i) : SV_Target
            {
                half4 c = tex2D(_MainTex, i.uv);
                float raw = SAMPLE_DEPTH_TEXTURE(_CameraDepthTexture, i.uvDepth);
                // nothing solid here: the painted sky, which has its haze painted in
                if (Linear01Depth(raw) > 0.9999) return c;
                float depth = LinearEyeDepth(raw);
                // the world point at eye depth t is the camera's position plus ray * t
                float3 ray = mul((float3x3)_HazeViewToWorld, i.viewRay);
                float metresPerDepth = length(ray);
                float3 dir = ray / metresPerDepth;
                float3 eye = _WorldSpaceCameraPos;
                // the stretch of the ray inside the haze box (slabs), up to the thing this pixel shows, in metres
                float3 safeDir = dir + 1e-6 * (step(0, dir) * 2 - 1);
                float3 tA = (_HazeBoxMin - eye) / safeDir;
                float3 tB = (_HazeBoxMax - eye) / safeDir;
                float3 tNear = min(tA, tB);
                float3 tFar = max(tA, tB);
                float enter = max(max(tNear.x, tNear.y), max(tNear.z, 0));
                float leave = min(min(tFar.x, tFar.y), min(tFar.z, depth * metresPerDepth));
                if (leave <= enter) return c;

                // how much haze the ray passes through: thickness summed along it, in metres
                float steps = max(_HazeSteps, 1);
                float stride = (leave - enter) / steps;
                float t = enter + stride * Jitter(i.pos.xy);
                float amount = 0;
                [loop]
                for (int k = 0; k < (int)steps; k++)
                {
                    amount += Thickness(eye + dir * t);
                    t += stride;
                }
                amount *= stride;
                float3 seen = exp(-_HazeScatter * amount);

                // what the haze scatters towards the eye: its share of the ambient, and the moon's light
                float3 light = _HazeColor + _HazeMoonLight * Phase(dot(-dir, _HazeMoonDirection), _HazeAnisotropy);
                c.rgb = c.rgb * seen + light * (1 - seen);

                // the lamps' glow in the haze: their light falls off with the square of the distance, and summed
                // along the ray that has a closed form; the haze's thickness is taken where the ray passes closest
                float3 glow = 0;
                int lamps = (int)min(_HazeLampCount, MAX_LAMPS);
                [loop]
                for (int j = 0; j < lamps; j++)
                {
                    float3 lamp = _HazeLampPositions[j].xyz;
                    float along = dot(lamp - eye, dir);
                    float miss = max(length(eye + dir * along - lamp), 0.3);
                    float summed = (atan((leave - along) / miss) - atan((enter - along) / miss)) / miss;
                    float nearest = clamp(along, enter, leave);
                    float thick = Thickness(eye + dir * nearest);
                    // dimmed by the haze between that place and the eye
                    float3 dim = exp(-_HazeScatter * amount * saturate((nearest - enter) / max(leave - enter, 1e-3)));
                    glow += _HazeScatter * thick * _HazeLampColors[j].rgb * summed * dim;
                }
                c.rgb += glow;
                return c;
            }
            ENDCG
        }
    }
}
