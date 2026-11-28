using System;

namespace Orthea.Sim
{
    /// <summary>Shared movement so the client can predict exactly what the server will decide.</summary>
    public static class Movement
    {
        public const float WalkSpeed = 6f;

        public static void Apply(ref float x, ref float z, float inputX, float inputZ, float dt,
            float minX, float minZ, float maxX, float maxZ, float speed = WalkSpeed)
        {
            float len = (float)Math.Sqrt(inputX * inputX + inputZ * inputZ);
            if (len > 1f) { inputX /= len; inputZ /= len; }
            x = Clamp(x + inputX * speed * dt, minX, maxX);
            z = Clamp(z + inputZ * speed * dt, minZ, maxZ);
        }

        public static float Clamp(float v, float lo, float hi) => v < lo ? lo : v > hi ? hi : v;
    }
}
