namespace Orthea.Sim
{
    /// <summary>
    /// Stateless, order-independent randomness. A draw is a pure function of
    /// (world seed, subject, step, salt), so processing cadence, restarts and catch-up
    /// never add or change rolls (design doc ch. 30: "a different processing cadence adds no occurrence rolls").
    /// </summary>
    public static class DeterministicRandom
    {
        public static ulong Hash(ulong seed, string subject, long step, int salt)
        {
            ulong h = 14695981039346656037UL ^ seed;
            foreach (char c in subject) { h ^= c; h *= 1099511628211UL; }
            h ^= (ulong)step * 0x9E3779B97F4A7C15UL;
            h ^= (ulong)(uint)salt * 0xBF58476D1CE4E5B9UL;
            return Mix(h);
        }

        /// <summary>Uniform double in [0, 1).</summary>
        public static double Unit(ulong seed, string subject, long step, int salt) =>
            (Hash(seed, subject, step, salt) >> 11) * (1.0 / (1UL << 53));

        public static int Range(ulong seed, string subject, long step, int salt, int minInclusive, int maxExclusive)
        {
            if (maxExclusive <= minInclusive) return minInclusive;
            return minInclusive + (int)(Hash(seed, subject, step, salt) % (ulong)(maxExclusive - minInclusive));
        }

        private static ulong Mix(ulong z)
        {
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            return z ^ (z >> 31);
        }
    }
}
