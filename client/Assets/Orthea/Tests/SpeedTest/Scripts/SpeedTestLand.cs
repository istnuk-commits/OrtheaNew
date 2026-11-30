using System;

namespace Orthea.Tests
{
    /// <summary>
    /// The shape of the speed test land, as plain numbers with no Unity types, so it can be checked outside Unity.
    /// The land is 2,048 m square and centred on the origin. X runs east, Z runs north, and heights are in metres.
    ///
    /// What is where (the guide is docs/speed-test.md):
    /// - a wide flat valley floor, from x = -400 to x = -112, with the straight 1 km path along x = -250, running north from the start;
    /// - west of the valley, a long gentle slope of about 7.5 degrees;
    /// - east of the valley, a long hill 150 m high: a 20 degree west side (the climb to the red tower), 24 and 23 degree
    ///   east and south sides, and one steep face of about 33 degrees at its north end;
    /// - north-east of the hill, low rolling land with gentle slopes;
    /// - a rim of higher ground all round the edge, so the land does not end in a cliff.
    /// The shape is fixed: the same numbers give the same land on every computer and every run.
    /// </summary>
    public static class SpeedTestLand
    {
        public const float HalfSize = 1024f;
        /// <summary>Metres between ground vertices.</summary>
        public const float Spacing = 4f;
        public const int Cells = 512;
        /// <summary>The walker stays inside this square (the rim of higher ground lies beyond it).</summary>
        public const float WalkLimit = 964f;

        public const float PathX = -250f;
        public const float StartZ = -500f;
        public const float PathLength = 1000f;
        public static readonly float[] PostDistances = { 100f, 250f, 500f, 1000f };

        public const float HillHeight = 150f;
        /// <summary>The red tower stands on the hilltop, straight east of the start, 600 m away on the map.</summary>
        public const float TowerX = 350f;
        public const float TowerZ = StartZ;

        private const double Deg = Math.PI / 180.0;

        // the valley floor ends here in the west; the gentle slope starts
        private const double WestSlopeStart = -400.0;
        private static readonly double WestSlopeGrade = Math.Tan(7.5 * Deg);

        // the flat top of the hill, and the grade of each of its sides
        private const double TopWest = 300.0, TopEast = 440.0, TopSouth = -600.0, TopNorth = -60.0;
        private static readonly double WestGrade = Math.Tan(20.0 * Deg);
        private static readonly double EastGrade = Math.Tan(24.0 * Deg);
        private static readonly double SouthGrade = Math.Tan(23.0 * Deg);
        private static readonly double NorthGrade = Math.Tan(33.0 * Deg);   // the steep face

        private const double RimHeight = 70.0;

        /// <summary>Where the hill's west side meets the valley floor.</summary>
        public static float HillWestFoot => (float)(TopWest - HillHeight / WestGrade);

        /// <summary>Where the steep face meets the ground below it.</summary>
        public static float HillNorthFoot => (float)(TopNorth + HillHeight / NorthGrade);

        public static float Height(double x, double z)
        {
            // a faint unevenness everywhere, so even the valley floor is not a perfect table
            var h = 0.3 * Noise(x / 55.0, z / 55.0, 3);

            // the gentle slope west of the valley
            var west = SMax(0.0, WestSlopeStart - x, 40.0);
            h += WestSlopeGrade * west + 4.0 * Noise(x / 230.0, z / 230.0, 7) * SmoothStep(0.0, 60.0, west);

            // the long hill
            var hill = Hill(x, z);
            h += hill + 1.5 * Noise(x / 170.0, z / 170.0, 5) * Clamp01(hill / 20.0);

            // low rolling land north-east of the hill
            var rolling = SmoothStep(-150.0, 100.0, x) * SmoothStep(180.0, 430.0, z);
            if (rolling > 0.0)
                h += rolling * (30.0 * Noise(x / 300.0 + 0.37, z / 300.0 + 0.61, 11) + 5.0 * Noise(x / 110.0, z / 110.0, 12));

            // the rim of higher ground at the edge of the land
            var edge = HalfSize - Math.Max(Math.Abs(x), Math.Abs(z));
            h += RimHeight * SmoothStep(220.0, 40.0, edge);
            return (float)h;
        }

        /// <summary>The hill without its small unevenness: a long ridge with a flat top and rounded edges.</summary>
        public static double Hill(double x, double z)
        {
            double top = HillHeight;
            var w = top + WestGrade * (x - TopWest);
            var e = top + EastGrade * (TopEast - x);
            var s = top + SouthGrade * (z - TopSouth);
            var n = top + NorthGrade * (TopNorth - z);
            var m = SMin(SMin(w, e, 16.0), SMin(s, n, 16.0), 16.0);
            m = SMin(m, top, 16.0);
            return SMax(m, 0.0, 10.0);
        }

        /// <summary>The steepest slope of the land here, in degrees (measured across one ground cell).</summary>
        public static float SlopeDegrees(double x, double z)
        {
            const double d = Spacing;
            var dx = (Height(x + d, z) - Height(x - d, z)) / (2 * d);
            var dz = (Height(x, z + d) - Height(x, z - d)) / (2 * d);
            return (float)(Math.Atan(Math.Sqrt(dx * dx + dz * dz)) / Deg);
        }

        // ---------------------------------------------------------------- helpers

        /// <summary>A smooth minimum: like Math.Min, but rounded where a and b are within k of each other.</summary>
        public static double SMin(double a, double b, double k)
        {
            var h = Math.Max(k - Math.Abs(a - b), 0.0) / k;
            return Math.Min(a, b) - h * h * k * 0.25;
        }

        public static double SMax(double a, double b, double k) => -SMin(-a, -b, k);

        public static double Clamp01(double v) => v < 0.0 ? 0.0 : v > 1.0 ? 1.0 : v;

        /// <summary>0 at a, 1 at b, smooth in between. Works with a greater than b too.</summary>
        public static double SmoothStep(double a, double b, double v)
        {
            var t = Clamp01((v - a) / (b - a));
            return t * t * (3.0 - 2.0 * t);
        }

        private static readonly double[] GradX = new double[256];
        private static readonly double[] GradY = new double[256];

        static SpeedTestLand()
        {
            for (var i = 0; i < 256; i++)
            {
                GradX[i] = Math.Cos(i * (2.0 * Math.PI / 256.0));
                GradY[i] = Math.Sin(i * (2.0 * Math.PI / 256.0));
            }
        }

        /// <summary>Smooth gradient noise, roughly between -0.7 and 0.7, the same on every computer.</summary>
        public static double Noise(double x, double y, int seed)
        {
            var fx = Math.Floor(x);
            var fy = Math.Floor(y);
            var ix = (int)fx;
            var iy = (int)fy;
            var rx = x - fx;
            var ry = y - fy;
            var u = rx * rx * rx * (rx * (rx * 6.0 - 15.0) + 10.0);
            var v = ry * ry * ry * (ry * (ry * 6.0 - 15.0) + 10.0);
            var a = Grad(ix, iy, seed, rx, ry);
            var b = Grad(ix + 1, iy, seed, rx - 1.0, ry);
            var c = Grad(ix, iy + 1, seed, rx, ry - 1.0);
            var d = Grad(ix + 1, iy + 1, seed, rx - 1.0, ry - 1.0);
            var ab = a + (b - a) * u;
            var cd = c + (d - c) * u;
            return ab + (cd - ab) * v;
        }

        private static double Grad(int ix, int iy, int seed, double x, double y)
        {
            var g = Hash((uint)ix, (uint)iy, (uint)seed) & 255u;
            return GradX[g] * x + GradY[g] * y;
        }

        /// <summary>Mixes three numbers into one well-spread number.</summary>
        public static uint Hash(uint a, uint b, uint c)
        {
            var h = a * 0x8DA6B343u ^ b * 0xD8163841u ^ c * 0xCB1AB31Fu;
            h ^= h >> 16;
            h *= 0x7FEB352Du;
            h ^= h >> 15;
            h *= 0x846CA68Bu;
            h ^= h >> 16;
            return h;
        }

        /// <summary>A fixed "random" number from 0 to 1 for (a, b, salt): used to scatter trees.</summary>
        public static float Random01(int a, int b, int salt) => (Hash((uint)a, (uint)b, (uint)salt) >> 8) * (1f / 16777216f);
    }
}
