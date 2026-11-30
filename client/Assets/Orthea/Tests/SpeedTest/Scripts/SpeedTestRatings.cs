using System;
using System.Globalization;
using System.IO;
using System.Text;

namespace Orthea.Tests
{
    /// <summary>
    /// The ratings given in the speed and camera test. Every rating is added as one line to a CSV file,
    /// so nothing is lost when Play stops, and the file can be sent as it is. The latest rating for each
    /// speed and camera pair is the one shown on screen. No Unity types, so it can be checked outside Unity.
    /// </summary>
    public sealed class SpeedTestRatings
    {
        public const string FileName = "speed-test-ratings.csv";
        private const string Header = "time,speed_m_per_s,camera,question,answer,answer_text,walked_m,walk_seconds";

        public static readonly int[] Speeds = { 4, 5, 6 };
        public static readonly string[] Cameras = { "close", "far" };
        /// <summary>Answers to "how does this speed feel?", keys F1 to F5. Index 0 means no answer yet.</summary>
        public static readonly string[] SpeedAnswers =
            { "", "much too slow", "a little too slow", "just right", "a little too fast", "much too fast" };
        /// <summary>Answers to "how big does the land feel?", keys G, H and J. Index 0 means no answer yet.</summary>
        public static readonly string[] LandAnswers = { "", "too small", "about right", "too large" };

        /// <summary>Latest speed answer (1 to 5, or 0) for [speed, camera].</summary>
        public readonly int[,] Speed = new int[3, 2];
        /// <summary>Latest land answer (1 to 3, or 0) for [speed, camera].</summary>
        public readonly int[,] Land = new int[3, 2];

        public string FilePath { get; }
        /// <summary>The last problem with the file, in plain words, or null.</summary>
        public string Error { get; private set; }
        /// <summary>How many ratings the file held when the test started.</summary>
        public int Earlier { get; private set; }

        public SpeedTestRatings(string folder)
        {
            FilePath = folder.TrimEnd('/', '\\') + "/" + FileName;
            Load();
        }

        private void Load()
        {
            try
            {
                if (!File.Exists(FilePath)) return;
                foreach (var line in File.ReadAllLines(FilePath))
                {
                    var f = line.Split(',');
                    if (f.Length < 5 || f[0] == "time") continue;
                    if (!int.TryParse(f[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out var speed)) continue;
                    if (!int.TryParse(f[4], NumberStyles.Integer, CultureInfo.InvariantCulture, out var answer)) continue;
                    var s = Array.IndexOf(Speeds, speed);
                    var c = Array.IndexOf(Cameras, f[2]);
                    if (s < 0 || c < 0) continue;
                    if (f[3] == "speed" && answer >= 1 && answer <= 5) Speed[s, c] = answer;
                    else if (f[3] == "land" && answer >= 1 && answer <= 3) Land[s, c] = answer;
                    else continue;
                    Earlier++;
                }
            }
            catch (Exception e)
            {
                Error = "Could not read the earlier ratings: " + e.Message;
            }
        }

        /// <summary>
        /// Adds one rating to the file and to the table. Returns false (and sets Error) when the file
        /// cannot be written, for example while it is open in Excel.
        /// </summary>
        public bool Record(int speedIndex, int cameraIndex, bool landQuestion, int answer, float walkedMetres, float walkSeconds)
        {
            var text = landQuestion ? LandAnswers[answer] : SpeedAnswers[answer];
            var line = string.Format(CultureInfo.InvariantCulture, "{0},{1},{2},{3},{4},{5},{6:0},{7:0.0}\n",
                DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss", CultureInfo.InvariantCulture),
                Speeds[speedIndex], Cameras[cameraIndex], landQuestion ? "land" : "speed", answer, text,
                walkedMetres, walkSeconds);
            try
            {
                var folder = Path.GetDirectoryName(FilePath);
                if (!string.IsNullOrEmpty(folder)) Directory.CreateDirectory(folder);
                var encoding = new UTF8Encoding(false);
                if (!File.Exists(FilePath)) File.WriteAllText(FilePath, Header + "\n", encoding);
                File.AppendAllText(FilePath, line, encoding);
                Error = null;
            }
            catch (Exception e)
            {
                Error = "Could not save to the ratings file (is it open in another program?): " + e.Message;
                return false;
            }
            if (landQuestion) Land[speedIndex, cameraIndex] = answer;
            else Speed[speedIndex, cameraIndex] = answer;
            return true;
        }
    }
}
