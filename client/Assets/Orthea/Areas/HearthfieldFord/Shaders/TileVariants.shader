// A lit surface that shows a different version of its tile in every tile cell, so snow, walls,
// bark and stone do not repeat the same picture every few metres.
//
// _MainTex and _BumpMap are tile sheets made by art/hearthfield-ford/tileset.py: several versions
// of one tile side by side. Every version shares the same thin border, so any version fits
// against any other and no seam shows where two cells meet.
//
// pickVersion() below must stay the same, sum for sum, as pick_version() in
// art/hearthfield-ford/tilevariants.py and the TileVariantUV node group in Blender. Every value
// in it is a whole number below 2^20, which 32-bit floats hold exactly, so Unity and Blender
// show the same version in every cell. art/hearthfield-ford/check_tiles.py compares them.
Shader "Orthea/TileVariants"
{
    Properties
    {
        _Color ("Tint", Color) = (1, 1, 1, 1)
        _MainTex ("Tile sheet (colour)", 2D) = "white" {}
        [NoScaleOffset] [Normal] _BumpMap ("Tile sheet (normals)", 2D) = "bump" {}
        _BumpScale ("Normal strength", Float) = 1
        _Glossiness ("Smoothness", Range(0, 1)) = 0.2
        _Metallic ("Metallic", Range(0, 1)) = 0
        _AmbientShare ("Share of the ambient light", Range(0, 1)) = 1
        // x, y: columns and rows of versions on the sheet. z: tile cells per UV unit. w: seed (a whole number)
        _Sheet ("Columns, rows, cells per UV unit, seed", Vector) = (4, 2, 2, 0)
    }
    SubShader
    {
        Tags { "RenderType" = "Opaque" }
        LOD 300

        CGPROGRAM
        #pragma surface surf Standard fullforwardshadows
        #pragma target 3.0

        sampler2D _MainTex;
        sampler2D _BumpMap;
        fixed4 _Color;
        float _BumpScale;
        half _Glossiness;
        half _Metallic;
        half _AmbientShare;
        float4 _Sheet;

        struct Input
        {
            float2 uv_MainTex;
        };

        // remainder of a whole number; the half keeps the division clear of whole results
        float imod(float x, float m)
        {
            return x - m * floor((x + 0.5) / m);
        }

        // h^3 mod 1013 shuffles 0..1012 without losing a value
        float cube(float h)
        {
            return imod(imod(h * h, 1013.0) * h, 1013.0);
        }

        // the version (0 .. count-1) shown in a tile cell
        float pickVersion(float2 cell, float seed, float count)
        {
            float cx = imod(cell.x, 1024.0);
            float cy = imod(cell.y, 1024.0);
            float h = cube(imod(cx + seed * 97.0, 1013.0));
            h = cube(imod(h + cy, 1013.0));
            h = cube(imod(h + cx * 7.0 + 13.0, 1013.0));
            return floor(h * count / 1013.0);
        }

        void surf(Input IN, inout SurfaceOutputStandard o)
        {
            float2 uv = IN.uv_MainTex * _Sheet.z;
            float2 cell = floor(uv);
            float2 inside = uv - cell;
            float n = pickVersion(cell, _Sheet.w, _Sheet.x * _Sheet.y);
            float row = floor((n + 0.5) / _Sheet.x);
            float col = n - row * _Sheet.x;
            float2 sheetUV = (inside + float2(col, row)) / _Sheet.xy;
            // The sheet UV jumps at every cell border. Left to itself the graphics card would read
            // that jump as "far away" and draw a blurred line there, so the blur level comes from
            // the unbroken UV instead.
            float2 dx = ddx(uv) / _Sheet.xy;
            float2 dy = ddy(uv) / _Sheet.xy;

            fixed4 c = tex2Dgrad(_MainTex, sheetUV, dx, dy) * _Color;
            o.Albedo = c.rgb;
            float3 normal = UnpackNormal(tex2Dgrad(_BumpMap, sheetUV, dx, dy));
            normal.xy *= _BumpScale;
            normal.z = sqrt(1.0 - saturate(dot(normal.xy, normal.xy)));
            o.Normal = normal;
            o.Metallic = _Metallic;
            o.Smoothness = _Glossiness;
            o.Occlusion = _AmbientShare;
            o.Alpha = 1.0;
        }
        ENDCG
    }
    FallBack "Diffuse"
}
