using System.Collections.Generic;
using System.Globalization;
using UnityEngine;
using UnityEngine.Rendering;

namespace Orthea.Tests
{
    /// <summary>A label that floats over a place in the speed test land. SpeedTest draws it on screen.</summary>
    public sealed class SpeedTestLabel
    {
        public string Text;
        public Vector3 Position;
        public Color Color = Color.white;
        /// <summary>How tall the letters look, in metres, when you are close enough for that to be readable.</summary>
        public float WorldHeight = 3f;
        /// <summary>Further away than this, the label is not shown.</summary>
        public float MaxDistance = 3000f;

        // worked out every frame by SpeedTest
        internal Vector2 Screen;
        internal int FontSize;
        internal bool OnScreen;
        internal bool Behind;
    }

    /// <summary>
    /// Builds the speed test land and everything on it, in code, when Play starts: the grey ground with its
    /// 10 m grid, the path and its distance posts, the red tower, and people, houses and trees for scale.
    /// Presentation only: no game rules, nothing saved.
    /// </summary>
    public static class SpeedTestWorld
    {
        public static readonly Color SkyColour = new Color(0.72f, 0.79f, 0.87f);
        public static readonly Color FogColour = new Color(0.80f, 0.82f, 0.85f);

        private static Shader _shader;
        private static Mesh _cube, _cylinder, _capsule, _cone;

        private static readonly CultureInfo Invariant = CultureInfo.InvariantCulture;

        // (x, z, angle in degrees) of each 6 x 8 x 5 m house
        private static readonly Vector3[] Houses =
        {
            new Vector3(-275f, -470f, 0f), new Vector3(-288f, -445f, 90f), new Vector3(-272f, -425f, 8f),
            new Vector3(-222f, -20f, 0f), new Vector3(-214f, 12f, 90f), new Vector3(-228f, 38f, 5f),
            new Vector3(-280f, 520f, 0f), new Vector3(-222f, 540f, 90f),
            new Vector3(-520f, -250f, 20f), new Vector3(-610f, 90f, -10f),
            new Vector3(395f, -440f, 0f),
            new Vector3(150f, 450f, 30f), new Vector3(170f, 475f, 120f),
            new Vector3(-160f, -650f, 0f),
        };

        // where 1.8 m people stand
        private static readonly Vector2[] People =
        {
            new Vector2(-254.5f, -495f), new Vector2(-256f, -497.5f),
            new Vector2(-244.5f, -440f), new Vector2(-256f, -360f), new Vector2(-245f, -300f), new Vector2(-255.5f, -180f),
            new Vector2(-244f, -90f), new Vector2(-256f, 60f), new Vector2(-245f, 180f), new Vector2(-255f, 330f),
            new Vector2(-244.5f, 440f),
            new Vector2(-243.5f, -398f), new Vector2(-243.5f, -248f), new Vector2(-243.5f, 2f), new Vector2(-243.5f, 502f),
            new Vector2(-180f, -300f), new Vector2(-330f, -200f), new Vector2(-150f, 50f), new Vector2(-360f, 420f),
            new Vector2(-140f, -496f), new Vector2(0f, -503.5f), new Vector2(100f, -496.5f), new Vector2(200f, -503.5f),
            new Vector2(300f, -496f), new Vector2(343f, -494f),
            new Vector2(150f, 40f), new Vector2(420f, 100f), new Vector2(260f, 190f),
            new Vector2(-500f, -420f), new Vector2(-640f, -120f), new Vector2(-560f, 220f), new Vector2(-720f, 480f),
            new Vector2(120f, 420f), new Vector2(320f, 620f), new Vector2(560f, 380f),
            new Vector2(400f, -300f), new Vector2(380f, -150f),
        };

        // (x, z, number of trees) of each small group of trees
        private static readonly Vector3[] TreeGroups =
        {
            new Vector3(-330f, -380f, 4), new Vector3(-170f, -200f, 5), new Vector3(-340f, 150f, 4), new Vector3(-160f, 330f, 5),
            new Vector3(-320f, 700f, 6), new Vector3(-180f, -760f, 5), new Vector3(-360f, -620f, 3),
            new Vector3(-480f, -560f, 6), new Vector3(-560f, -150f, 5), new Vector3(-700f, 50f, 7), new Vector3(-520f, 400f, 5),
            new Vector3(-760f, -400f, 6), new Vector3(-650f, 650f, 6),
            new Vector3(60f, -300f, 5), new Vector3(150f, -700f, 4), new Vector3(0f, -620f, 4),
            new Vector3(420f, -300f, 5), new Vector3(380f, -150f, 4), new Vector3(420f, -580f, 3),
            new Vector3(300f, 230f, 5), new Vector3(560f, 270f, 6), new Vector3(200f, 520f, 6), new Vector3(420f, 700f, 7),
            new Vector3(650f, 460f, 5), new Vector3(-40f, 640f, 5),
            new Vector3(650f, -300f, 4), new Vector3(850f, -100f, 5),
            new Vector3(-200f, -870f, 5), new Vector3(100f, -880f, 4),
        };

        /// <summary>Where the walker starts, facing north along the path.</summary>
        public static Vector3 Start => Ground(SpeedTestLand.PathX, SpeedTestLand.StartZ);

        public static Vector3 Tower => Ground(SpeedTestLand.TowerX, SpeedTestLand.TowerZ);

        /// <summary>Map distance from the start to the red tower along the trail.</summary>
        public static float TowerDistance => SpeedTestLand.TowerX - SpeedTestLand.PathX;

        public static Vector3 Ground(float x, float z) => new Vector3(x, SpeedTestLand.Height(x, z), z);

        /// <summary>Builds everything under root and returns the labels to float over it.</summary>
        public static List<SpeedTestLabel> Build(Transform root)
        {
            _cube = PrimitiveMesh(PrimitiveType.Cube);
            _cylinder = PrimitiveMesh(PrimitiveType.Cylinder);
            _capsule = PrimitiveMesh(PrimitiveType.Capsule);
            _cone = ConeMesh(16);

            var grid = GridTexture();
            var ground = Lit(Color.white, grid);
            var path = Lit(new Color(0.80f, 0.76f, 0.68f), grid);
            var trail = Lit(new Color(0.96f, 0.66f, 0.56f), grid);
            var person = Lit(new Color(0.30f, 0.42f, 0.66f));
            var wall = Lit(new Color(0.80f, 0.76f, 0.70f));
            var door = Lit(new Color(0.24f, 0.20f, 0.18f));
            var bark = Lit(new Color(0.34f, 0.28f, 0.23f));
            var needles = Lit(new Color(0.25f, 0.34f, 0.27f));
            var white = Lit(new Color(0.92f, 0.92f, 0.90f));
            var yellow = Lit(new Color(0.96f, 0.80f, 0.18f));
            var red = Lit(new Color(0.78f, 0.10f, 0.07f));
            var darkRed = Lit(new Color(0.50f, 0.06f, 0.05f));

            SkyAndLight(root);
            BuildGround(Group(root, "Ground"), ground);
            OuterLand(Group(root, "Land beyond the edge"), ground);

            var labels = new List<SpeedTestLabel>();
            var marks = Group(root, "Path and landmarks");
            var px = SpeedTestLand.PathX;
            var sz = SpeedTestLand.StartZ;
            Strip("Path", marks, path, new Vector2(px, sz - 2f), new Vector2(px, sz + SpeedTestLand.PathLength + 12f), 3f, 0.10f);
            Strip("Trail to the red tower", marks, trail, new Vector2(px + 1.5f, sz), new Vector2(SpeedTestLand.TowerX - 3f, sz), 2f, 0.12f);

            // the start: a white gate just south of where you stand
            var gateZ = sz - 3f;
            foreach (var gx in new[] { px - 3.5f, px + 3.5f })
            {
                var g = Ground(gx, gateZ);
                Solid(Shape("Start gate post", _cylinder, white, marks, g + Vector3.up * 2.2f, new Vector3(0.3f, 2.4f, 0.3f)));
            }
            var gate = Ground(px, gateZ);
            Shape("Start gate bar", _cube, white, marks, gate + Vector3.up * 4.45f, new Vector3(7.3f, 0.3f, 0.3f));
            labels.Add(new SpeedTestLabel { Text = "Start", Position = gate + Vector3.up * 6.5f, WorldHeight = 2.5f });
            labels.Add(new SpeedTestLabel
            {
                Text = "Trail to the red tower, " + Metres(TowerDistance), Position = Ground(px + 14f, sz) + Vector3.up * 2.5f,
                Color = new Color(1f, 0.75f, 0.68f), WorldHeight = 1.4f, MaxDistance = 250f,
            });

            // posts beside the path at 100, 250, 500 and 1,000 m
            foreach (var d in SpeedTestLand.PostDistances)
            {
                var g = Ground(px + 4f, sz + d);
                Solid(Shape("Post " + Metres(d), _cylinder, white, marks, g + Vector3.up * 3.0f, new Vector3(0.3f, 3.2f, 0.3f)));
                Solid(Shape("Post board " + Metres(d), _cube, yellow, marks, g + Vector3.up * 5.6f, new Vector3(3.0f, 1.6f, 0.2f)));
                labels.Add(new SpeedTestLabel
                {
                    Text = Metres(d), Position = g + Vector3.up * 9f, Color = new Color(1f, 0.88f, 0.35f), WorldHeight = 4f,
                });
            }

            // the red tower on the hilltop
            var t = Tower;
            Solid(Shape("Red tower", _cube, red, marks, t + Vector3.up * 14f, new Vector3(5f, 32f, 5f)));
            Solid(Shape("Red tower top", _cube, darkRed, marks, t + Vector3.up * 31.5f, new Vector3(7f, 3f, 7f)));
            labels.Add(new SpeedTestLabel
            {
                Text = "Red tower: " + Metres(TowerDistance) + " from the start, " + Metres(t.y - Start.y) + " up",
                Position = t + Vector3.up * 38f, Color = new Color(1f, 0.55f, 0.50f), WorldHeight = 6f, MaxDistance = 4000f,
            });

            // signs that name the slopes, so a feeling can be matched with a number
            var info = new Color(0.90f, 0.95f, 1f);
            labels.Add(new SpeedTestLabel { Text = "Hill side, about 20 degrees", Position = Ground(40f, sz + 12f) + Vector3.up * 4f, Color = info, WorldHeight = 2.5f, MaxDistance = 600f });
            labels.Add(new SpeedTestLabel { Text = "Steep face, about 33 degrees", Position = Ground(150f, 70f) + Vector3.up * 5f, Color = info, WorldHeight = 4f, MaxDistance = 1200f });
            labels.Add(new SpeedTestLabel { Text = "Gentle slope, about 7 degrees", Position = Ground(-560f, -300f) + Vector3.up * 4f, Color = info, WorldHeight = 4f, MaxDistance = 900f });
            labels.Add(new SpeedTestLabel { Text = "Rolling land, up to about 10 degrees", Position = Ground(300f, 560f) + Vector3.up * 4f, Color = info, WorldHeight = 4f, MaxDistance = 900f });

            var people = Group(root, "People (1.8 m)");
            foreach (var p in People)
            {
                var g = Ground(p.x, p.y);
                Solid(Shape("Person", _capsule, person, people, g + Vector3.up * 0.85f, new Vector3(0.7f, 0.9f, 0.7f)));
            }

            var houses = Group(root, "Houses (6 x 8 x 5 m)");
            foreach (var h in Houses) House(houses, h, wall, door);

            Trees(Group(root, "Trees (10 to 20 m)"), bark, needles);
            return labels;
        }

        private static string Metres(float m) => m.ToString("N0", Invariant) + " m";

        // ---------------------------------------------------------------- sky, light, fog

        private static void SkyAndLight(Transform root)
        {
            var sun = new GameObject("Sun").AddComponent<Light>();
            sun.transform.SetParent(root, false);
            sun.type = LightType.Directional;
            sun.transform.rotation = Quaternion.Euler(42f, 150f, 0f);
            sun.color = new Color(1f, 0.97f, 0.92f);
            sun.intensity = 1.05f;
            sun.shadows = LightShadows.Soft;
            sun.shadowStrength = 0.75f;

            RenderSettings.sun = sun;
            RenderSettings.skybox = null;
            var ambient = new Color(0.56f, 0.58f, 0.62f);
            RenderSettings.ambientMode = AmbientMode.Flat;
            RenderSettings.ambientLight = ambient;
            var probe = new SphericalHarmonicsL2();
            probe.AddAmbientLight(QualitySettings.activeColorSpace == ColorSpace.Linear ? ambient.linear : ambient);
            RenderSettings.ambientProbe = probe;
            RenderSettings.ambientIntensity = 1f;

            // light grey haze, only far away
            RenderSettings.fog = true;
            RenderSettings.fogMode = FogMode.Linear;
            RenderSettings.fogColor = FogColour;
            RenderSettings.fogStartDistance = 900f;
            RenderSettings.fogEndDistance = 3600f;
        }

        // ---------------------------------------------------------------- ground

        private static void BuildGround(Transform parent, Material material)
        {
            const int cells = SpeedTestLand.Cells;
            const int chunkCells = 64;   // 65 x 65 vertices per piece, well under the 65,000 limit
            const float s = SpeedTestLand.Spacing;
            const float half = SpeedTestLand.HalfSize;
            const int n = cells + 1;
            const int stride = n + 2;

            // heights on the whole grid, with one extra row all round for the normals at the edges
            var heights = new float[stride * stride];
            for (var j = 0; j < stride; j++)
                for (var i = 0; i < stride; i++)
                    heights[j * stride + i] = SpeedTestLand.Height(-half + (i - 1) * s, -half + (j - 1) * s);
            float H(int i, int j) => heights[(j + 1) * stride + i + 1];

            const int side = chunkCells + 1;
            var triangles = new int[chunkCells * chunkCells * 6];
            var t = 0;
            for (var j = 0; j < chunkCells; j++)
                for (var i = 0; i < chunkCells; i++)
                {
                    var v0 = j * side + i;
                    triangles[t++] = v0;
                    triangles[t++] = v0 + side;
                    triangles[t++] = v0 + 1;
                    triangles[t++] = v0 + 1;
                    triangles[t++] = v0 + side;
                    triangles[t++] = v0 + side + 1;
                }

            for (var cz = 0; cz < cells / chunkCells; cz++)
                for (var cx = 0; cx < cells / chunkCells; cx++)
                {
                    var vertices = new Vector3[side * side];
                    var normals = new Vector3[side * side];
                    var uvs = new Vector2[side * side];
                    for (var j = 0; j < side; j++)
                        for (var i = 0; i < side; i++)
                        {
                            var gi = cx * chunkCells + i;
                            var gj = cz * chunkCells + j;
                            var x = -half + gi * s;
                            var z = -half + gj * s;
                            var k = j * side + i;
                            vertices[k] = new Vector3(x, H(gi, gj), z);
                            normals[k] = new Vector3(H(gi - 1, gj) - H(gi + 1, gj), 2f * s, H(gi, gj - 1) - H(gi, gj + 1)).normalized;
                            uvs[k] = new Vector2(x / 100f, z / 100f);   // one grid texture per 100 m
                        }
                    var mesh = new Mesh { name = "Ground " + cx + "," + cz };
                    mesh.vertices = vertices;
                    mesh.normals = normals;
                    mesh.uv = uvs;
                    mesh.triangles = triangles;
                    mesh.RecalculateBounds();
                    var go = new GameObject(mesh.name);
                    go.transform.SetParent(parent, false);
                    go.AddComponent<MeshFilter>().sharedMesh = mesh;
                    go.AddComponent<MeshRenderer>().sharedMaterial = material;
                    go.AddComponent<MeshCollider>().sharedMesh = mesh;
                }
        }

        /// <summary>Flat land all round the edge, seen only from high up, so the world does not end in empty sky.</summary>
        private static void OuterLand(Transform parent, Material material)
        {
            const float h = SpeedTestLand.HalfSize;
            const float far = 8000f;
            var rects = new[]
            {
                new Rect(-far, h, 2f * far, far - h), new Rect(-far, -far, 2f * far, far - h),
                new Rect(h, -h, far - h, 2f * h), new Rect(-far, -h, far - h, 2f * h),
            };
            var vertices = new List<Vector3>();
            var uvs = new List<Vector2>();
            var normals = new List<Vector3>();
            var triangles = new List<int>();
            foreach (var r in rects)
            {
                var b = vertices.Count;
                foreach (var c in new[] { new Vector2(r.xMin, r.yMin), new Vector2(r.xMax, r.yMin), new Vector2(r.xMin, r.yMax), new Vector2(r.xMax, r.yMax) })
                {
                    vertices.Add(new Vector3(c.x, 0f, c.y));
                    uvs.Add(c / 100f);
                    normals.Add(Vector3.up);
                }
                triangles.AddRange(new[] { b, b + 2, b + 1, b + 1, b + 2, b + 3 });
            }
            var mesh = new Mesh { name = "Land beyond the edge" };
            mesh.SetVertices(vertices);
            mesh.SetNormals(normals);
            mesh.SetUVs(0, uvs);
            mesh.SetTriangles(triangles, 0);
            mesh.RecalculateBounds();
            var go = new GameObject(mesh.name);
            go.transform.SetParent(parent, false);
            go.AddComponent<MeshFilter>().sharedMesh = mesh;
            go.AddComponent<MeshRenderer>().sharedMaterial = material;
        }

        /// <summary>A flat band lying on the ground from one point to another, such as the path.</summary>
        private static void Strip(string name, Transform parent, Material material, Vector2 from, Vector2 to, float width, float lift)
        {
            var length = Vector2.Distance(from, to);
            var steps = Mathf.Max(1, Mathf.CeilToInt(length / 2f));
            var dir = (to - from) / length;
            var side = new Vector2(dir.y, -dir.x) * (width * 0.5f);   // to the right of the direction
            var vertices = new Vector3[(steps + 1) * 2];
            var normals = new Vector3[vertices.Length];
            var uvs = new Vector2[vertices.Length];
            for (var k = 0; k <= steps; k++)
            {
                var c = from + dir * (length * k / steps);
                for (var e = 0; e < 2; e++)
                {
                    var p = e == 0 ? c - side : c + side;
                    var i = k * 2 + e;
                    vertices[i] = new Vector3(p.x, SpeedTestLand.Height(p.x, p.y) + lift, p.y);
                    normals[i] = LandNormal(p.x, p.y);
                    uvs[i] = p / 100f;
                }
            }
            var triangles = new int[steps * 6];
            for (var k = 0; k < steps; k++)
            {
                var a = k * 2;
                triangles[k * 6] = a;
                triangles[k * 6 + 1] = a + 2;
                triangles[k * 6 + 2] = a + 1;
                triangles[k * 6 + 3] = a + 1;
                triangles[k * 6 + 4] = a + 2;
                triangles[k * 6 + 5] = a + 3;
            }
            var mesh = new Mesh { name = name, vertices = vertices, normals = normals, uv = uvs, triangles = triangles };
            mesh.RecalculateBounds();
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            go.AddComponent<MeshFilter>().sharedMesh = mesh;
            var renderer = go.AddComponent<MeshRenderer>();
            renderer.sharedMaterial = material;
            renderer.shadowCastingMode = ShadowCastingMode.Off;
        }

        private static Vector3 LandNormal(float x, float z)
        {
            const float d = SpeedTestLand.Spacing;
            var dx = SpeedTestLand.Height(x - d, z) - SpeedTestLand.Height(x + d, z);
            var dz = SpeedTestLand.Height(x, z - d) - SpeedTestLand.Height(x, z + d);
            return new Vector3(dx, 2f * d, dz).normalized;
        }

        /// <summary>Plain grey with a faint line every 10 m and a stronger line every 100 m. One texture covers 100 x 100 m.</summary>
        private static Texture2D GridTexture()
        {
            const int size = 1024;
            const float metresPerPixel = 100f / size;
            var faint = new float[size];
            var strong = new float[size];
            for (var i = 0; i < size; i++)
            {
                var m = (i + 0.5f) * metresPerPixel;
                var to10 = Mathf.Abs(m - 10f * Mathf.Round(m / 10f));
                var to100 = Mathf.Min(m, 100f - m);
                faint[i] = Mathf.Clamp01((0.09f - to10) / metresPerPixel + 0.5f);
                strong[i] = Mathf.Clamp01((0.25f - to100) / metresPerPixel + 0.5f);
            }
            var pixels = new Color32[size * size];
            for (var j = 0; j < size; j++)
                for (var i = 0; i < size; i++)
                {
                    var f = Mathf.Max(faint[i], faint[j]);
                    var s = Mathf.Max(strong[i], strong[j]);
                    var v = Mathf.Lerp(Mathf.Lerp(0.62f, 0.54f, f), 0.40f, s);
                    var b = (byte)Mathf.RoundToInt(v * 255f);
                    pixels[j * size + i] = new Color32(b, b, b, 255);
                }
            var texture = new Texture2D(size, size, TextureFormat.RGBA32, true)
            {
                name = "Speed test grid",
                wrapMode = TextureWrapMode.Repeat,
                filterMode = FilterMode.Trilinear,
                anisoLevel = 8,
            };
            texture.SetPixels32(pixels);
            texture.Apply(true, true);
            return texture;
        }

        // ---------------------------------------------------------------- things for scale

        private static void House(Transform parent, Vector3 spec, Material wall, Material door)
        {
            var at = new Vector2(spec.x, spec.y);
            var rotation = Quaternion.Euler(0f, spec.z, 0f);
            var low = float.MaxValue;
            foreach (var corner in new[] { new Vector3(-3f, 0f, -4f), new Vector3(3f, 0f, -4f), new Vector3(-3f, 0f, 4f), new Vector3(3f, 0f, 4f) })
            {
                var c = rotation * corner;
                low = Mathf.Min(low, SpeedTestLand.Height(at.x + c.x, at.y + c.z));
            }
            // 5 m tall above its lowest corner, sunk 0.5 m so no gap shows on a slope
            var house = Shape("House", _cube, wall, parent, new Vector3(at.x, low + 2.25f, at.y), new Vector3(6f, 5.5f, 8f), rotation);
            Solid(house);
            var doorAt = new Vector3(at.x, 0f, at.y) + rotation * new Vector3(3.03f, 0f, 0f);
            var doorGround = SpeedTestLand.Height(doorAt.x, doorAt.z);
            doorAt.y = Mathf.Max(low, doorGround) + 1f;
            Shape("Door (2 m)", _cube, door, parent, doorAt, new Vector3(0.1f, 2f, 1f), rotation);
        }

        private static void Trees(Transform parent, Material bark, Material needles)
        {
            var houses = new List<Vector2>();
            foreach (var h in Houses) houses.Add(new Vector2(h.x, h.y));
            var tower = new Vector2(SpeedTestLand.TowerX, SpeedTestLand.TowerZ);
            for (var g = 0; g < TreeGroups.Length; g++)
            {
                var group = TreeGroups[g];
                for (var k = 0; k < (int)group.z; k++)
                {
                    var angle = SpeedTestLand.Random01(g, k, 1) * Mathf.PI * 2f;
                    var radius = 4f + 18f * Mathf.Sqrt(SpeedTestLand.Random01(g, k, 2));
                    var p = new Vector2(group.x + Mathf.Cos(angle) * radius, group.y + Mathf.Sin(angle) * radius);
                    if (!TreeAllowed(p, houses, tower)) continue;
                    var height = 10f + 10f * SpeedTestLand.Random01(g, k, 3);
                    Tree(parent, p, height, bark, needles);
                }
            }
        }

        private static bool TreeAllowed(Vector2 p, List<Vector2> houses, Vector2 tower)
        {
            var px = SpeedTestLand.PathX;
            var sz = SpeedTestLand.StartZ;
            if (Mathf.Abs(p.x - px) < 10f && p.y > sz - 20f && p.y < sz + SpeedTestLand.PathLength + 20f) return false;
            if (Mathf.Abs(p.y - sz) < 10f && p.x > px - 10f && p.x < SpeedTestLand.TowerX + 10f) return false;
            if (Vector2.Distance(p, tower) < 25f) return false;
            foreach (var h in houses)
                if (Vector2.Distance(p, h) < 10f) return false;
            foreach (var person in People)
                if (Vector2.Distance(p, person) < 4f) return false;
            return Mathf.Abs(p.x) < SpeedTestLand.WalkLimit && Mathf.Abs(p.y) < SpeedTestLand.WalkLimit;
        }

        private static void Tree(Transform parent, Vector2 at, float height, Material bark, Material needles)
        {
            var y = SpeedTestLand.Height(at.x, at.y) - 0.3f;
            var trunkHeight = height * 0.22f;
            var trunkRadius = 0.18f + height * 0.012f;
            Solid(Shape("Tree trunk", _cylinder, bark, parent, new Vector3(at.x, y + trunkHeight * 0.5f, at.y),
                new Vector3(trunkRadius * 2f, trunkHeight * 0.5f, trunkRadius * 2f)));
            var coneBase = y + trunkHeight * 0.75f;
            var coneHeight = y + 0.3f + height - coneBase;
            var coneRadius = height * 0.21f;
            Shape("Tree (" + height.ToString("0", Invariant) + " m)", _cone, needles, parent, new Vector3(at.x, coneBase, at.y),
                new Vector3(coneRadius, coneHeight, coneRadius));
        }

        // ---------------------------------------------------------------- small helpers

        private static Transform Group(Transform root, string name)
        {
            var t = new GameObject(name).transform;
            t.SetParent(root, false);
            return t;
        }

        /// <summary>A shape that is only seen. Call Solid on it to make it something you bump into.</summary>
        public static GameObject Shape(string name, Mesh mesh, Material material, Transform parent, Vector3 position, Vector3 scale,
            Quaternion? rotation = null)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            go.transform.SetPositionAndRotation(position, rotation ?? Quaternion.identity);
            go.transform.localScale = scale;
            go.AddComponent<MeshFilter>().sharedMesh = mesh;
            go.AddComponent<MeshRenderer>().sharedMaterial = material;
            return go;
        }

        /// <summary>Gives a cube a box collider, and a cylinder or capsule a capsule collider, fitted to its mesh.</summary>
        private static void Solid(GameObject go)
        {
            var mesh = go.GetComponent<MeshFilter>().sharedMesh;
            if (mesh == _cube) go.AddComponent<BoxCollider>();
            else go.AddComponent<CapsuleCollider>();
        }

        public static Mesh CapsuleMesh => _capsule != null ? _capsule : (_capsule = PrimitiveMesh(PrimitiveType.Capsule));

        public static Mesh CubeMesh => _cube != null ? _cube : (_cube = PrimitiveMesh(PrimitiveType.Cube));

        /// <summary>A material with the Standard shader, matt, without reflections.</summary>
        public static Material Lit(Color colour, Texture texture = null)
        {
            if (_shader == null) _shader = Shader.Find("Standard");
            if (_shader == null) _shader = Shader.Find("Legacy Shaders/Diffuse");
            var m = new Material(_shader) { color = colour, enableInstancing = true };
            if (texture != null) m.mainTexture = texture;
            if (m.HasProperty("_Glossiness")) m.SetFloat("_Glossiness", 0.08f);
            if (m.HasProperty("_GlossyReflections"))
            {
                m.SetFloat("_GlossyReflections", 0f);
                m.EnableKeyword("_GLOSSYREFLECTIONS_OFF");
            }
            if (m.HasProperty("_SpecularHighlights"))
            {
                m.SetFloat("_SpecularHighlights", 0f);
                m.EnableKeyword("_SPECULARHIGHLIGHTS_OFF");
            }
            return m;
        }

        /// <summary>The mesh Unity uses for one of its built-in shapes.</summary>
        private static Mesh PrimitiveMesh(PrimitiveType type)
        {
            var go = GameObject.CreatePrimitive(type);
            var mesh = go.GetComponent<MeshFilter>().sharedMesh;
            go.SetActive(false);
            Object.Destroy(go);
            return mesh;
        }

        /// <summary>A cone 1 m wide at the base (radius 1) and 1 m tall, with its base at the origin.</summary>
        private static Mesh ConeMesh(int sides)
        {
            var vertices = new Vector3[sides * 3];
            var normals = new Vector3[sides * 3];
            var triangles = new int[sides * 3];
            for (var i = 0; i < sides; i++)
            {
                var a0 = i * Mathf.PI * 2f / sides;
                var a1 = (i + 1) * Mathf.PI * 2f / sides;
                var am = (a0 + a1) * 0.5f;
                var b = i * 3;
                vertices[b] = new Vector3(Mathf.Cos(a0), 0f, Mathf.Sin(a0));
                vertices[b + 1] = Vector3.up;
                vertices[b + 2] = new Vector3(Mathf.Cos(a1), 0f, Mathf.Sin(a1));
                normals[b] = new Vector3(Mathf.Cos(a0), 1f, Mathf.Sin(a0)).normalized;
                normals[b + 1] = new Vector3(Mathf.Cos(am), 1f, Mathf.Sin(am)).normalized;
                normals[b + 2] = new Vector3(Mathf.Cos(a1), 1f, Mathf.Sin(a1)).normalized;
                triangles[b] = b;
                triangles[b + 1] = b + 1;
                triangles[b + 2] = b + 2;
            }
            var mesh = new Mesh { name = "Cone", vertices = vertices, normals = normals, triangles = triangles };
            mesh.RecalculateBounds();
            return mesh;
        }
    }
}
