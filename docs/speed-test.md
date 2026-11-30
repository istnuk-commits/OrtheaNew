# Speed and camera test (Windows, about two hours)

This test helps decide how fast characters walk in Orthea. The design measures the world in walking minutes, so the walking speed decides how much land must be built. A ten-minute walk covers 2.4 km at 4 metres per second (m/s), 3 km at 5 m/s and 3.6 km at 6 m/s, so at 4 m/s the same minutes need less than half the land that 6 m/s needs.

You will walk at three speeds (4, 5 and 6 m/s), each with two camera distances, on plain grey land with real slopes. For each of the six pairs you say how the speed feels and whether the land feels too small or too large. The game uses 6 m/s for now, as a placeholder until this test.

The land is plain on purpose, so that only the speed and the distances are judged:

- You start at a white gate in a wide flat valley. A straight **path** runs 1 km north from it, with yellow **posts at 100 m, 250 m, 500 m and 1,000 m**.
- East of the valley there is **a long hill**, 150 m high, with a **red tower** on top. A reddish **trail** leads straight from the start up the hill to the tower. It is 600 m on the map, with a 20 degree climb.
- At the north end of the hill there is **a steep face** of about 33 degrees. West of the valley there is **a gentle slope** of about 7 degrees, and north of the hill there is **rolling land**.
- For scale, there are blue people 1.8 m tall (the same height as you), houses 6 by 8 m and 5 m tall with a 2 m door, and trees 10 to 20 m tall.
- The ground has a faint line every 10 m and a stronger line every 100 m.

It is a test only. Nothing in it changes the game, and the normal game (the **Host a world** menu) is unchanged.

## 1. Get the updated project

You need Unity 6 and the game project, the same as for the Hearthfield Ford showcase. If you have not set them up yet, follow steps 1 to 3 of [getting-started.md](getting-started.md) first.

1. Get the copy of the project that contains this test, the same way you got the showcase. On GitHub that is the branch named in the pull request.
2. If you downloaded a zip file, right-click it, choose **Extract All…**, and in Unity Hub add the new `client` folder with **Add**, then **Add project from disk** (step 3 of the getting-started guide).
3. Open the project from Unity Hub. **The first open after an update can take 5 to 10 minutes** while Unity imports everything.
4. Unity may build and open the Hearthfield Ford showcase by itself first. That's expected. Let it finish.

## 2. Open the test

1. In the menu bar at the top of Unity, choose **Orthea → Speed and camera test**.
2. If Unity asks whether to save changes to the scene that is open, click **Don't Save**, unless you changed something yourself that you want to keep.
3. The test scene opens. The **Game** view may say "No cameras rendering". That's expected: the land is built when you press Play.
4. In the **Game** view, set the size dropdown (top left of the Game view, usually "Free Aspect") to **16:9** or **Full HD (1920x1080)**. Then, in the dropdown at the top right of the Game view (it usually says **Play Focused**), choose **Play Maximized**. In older versions of Unity this is a button named **Maximize On Play**.
5. Click the **▶ Play** button. Building the land takes a few seconds.
6. Click once inside the **Game** view, so it gets your keyboard and mouse.

Next time, you only need steps 1, 5 and 6.

## 3. Controls

- **W A S D** or the **arrow keys** walk. W walks the way the camera looks. To turn, hold the **right mouse button** and move the mouse left or right. The camera swings round, and W then walks that way. A and D step sideways and S walks towards the camera, so use W for the timed walks.
- **1**, **2** and **3** set the walking speed to **4**, **5** or **6 m/s**.
- **C** switches between the **close** camera (4 m behind you, 1.6 m up) and the **far** camera (9 m behind you, 3.5 m up).
- **R** takes you back to the start and clears the clock and the distance.
- **F1 to F5** rate the speed you are testing: 1 much too slow, 2 a little too slow, 3 just right, 4 a little too fast, 5 much too fast.
- **G**, **H** and **J** say how big the land feels: G too small, H about right, J too large.
- **Esc** hides or shows the help text.

The panel at the top left shows your speed, your camera, how far you have walked and for how long. The clock starts with your first step after R. It also shows the time when you first pass each post, reach the red tower and get back to the start.

The panel at the top right shows your ratings for all six pairs, with the pair you are testing in yellow. It also has buttons you can click instead of the rating keys. On many laptops the F keys control the volume or the screen. If F1 to F5 do nothing, hold the **Fn** key while you press them, or click the buttons.

Every rating is saved at once. If you change your mind, rate again: the latest rating for a pair is the one that counts.

## 4. The afternoon routine (about 1.5 to 2 hours)

**Warm-up, about 10 minutes.** Walk around freely. Try all three speeds and both cameras, and get used to the keys. Don't rate anything yet.

**Six rounds, about 10 to 12 minutes each.** Do the pairs in this order, so that the speeds are mixed:

1. 5 m/s, far camera
2. 4 m/s, close camera
3. 6 m/s, far camera
4. 5 m/s, close camera
5. 4 m/s, far camera
6. 6 m/s, close camera

In each round:

1. Press the speed key (1, 2 or 3) and, if needed, C, until the top-left panel shows the pair. Then press **R**.
2. Walk north along the path to the **500 m post**. Hold the right mouse button and move the mouse until the camera looks back along the path, then walk back to the start gate with W.
3. At the start, hold the right mouse button and turn until the reddish trail runs straight ahead of you, then walk with W up the hill to the **red tower**.
4. Rate the speed with **F1 to F5** and the land with **G, H or J**.
5. Take a short break before the next round.

At 4 m/s the walking in one round takes about 7 minutes. At 6 m/s it takes about 4.5 minutes.

While you walk, think about the real game. Would you be happy to walk like this on a long journey? Does the 500 m post feel near or far? Does the hill feel like a real climb or like a small bump? Does the valley feel wide?

**Free walk, about 20 to 30 minutes.** Choose the speed and camera you liked best and walk wherever you want: the steep face at the north end of the hill, the gentle slope in the west, the 1,000 m post, the top of the hill. Switch speeds now and then to compare. If your opinion changes, rate again.

## 5. What to send back

1. **The ratings file.** Its full path is shown in the top-right panel under "Every rating is saved at once to this file". Click **Open the folder** to see it in File Explorer, or **Copy the path** to copy it. It is usually something like `C:\Users\YourName\AppData\LocalLow\DefaultCompany\client\speed-test-ratings.csv`. Attach that file in the project thread.
2. **A sentence or two** on which speed and which camera felt best, and whether the land felt too small, about right or too large.

The file keeps every rating with the time it was given, so trying a pair more than once is fine.

## If something goes wrong

- **The Orthea menu has no "Speed and camera test":** there is a script error. Open **Window → General → Console**, copy the first red line and send it to Claude.
- **Nothing happens when you press keys:** click inside the Game view first.
- **The panel says it could not save to the ratings file:** the file is probably open in Excel or another program. Close it there, then give the rating again.
- **The connection menu of the normal game appears instead of the test:** a different scene is open. Stop Play and choose **Orthea → Speed and camera test** again.
- **It runs slowly:** open **Edit → Project Settings → Quality** and choose a lower level such as **Medium**.
- **You want to start fresh:** stop Play, delete `Assets/Orthea/Tests/SpeedTest/SpeedTest.unity` in the Project window, then choose **Orthea → Speed and camera test** again. Your ratings file is kept.

## How it is made (for developers)

- Everything is in `client/Assets/Orthea/Tests/SpeedTest/`. `Editor/SpeedTestMenu.cs` makes the scene once: an empty scene with one object named **Orthea Speed Test**, which tells the normal client (`OrtheaBootstrap`) to stay out.
- `Scripts/SpeedTestLand.cs` is the shape of the land as plain numbers (no Unity types): smooth deterministic noise plus a shaped valley, slope, hill and rim. It can be checked outside Unity.
- `Scripts/SpeedTestWorld.cs` builds the ground as 64 mesh pieces (4 m between vertices, with mesh colliders), the grid texture, the path, posts, tower, people, houses and trees when Play starts.
- `Scripts/SpeedTest.cs` is the walker (a CharacterController that keeps the chosen speed over the map on any slope), the camera, the clock and the on-screen panels.
- `Scripts/SpeedTestRatings.cs` writes the ratings to `speed-test-ratings.csv` in Unity's `Application.persistentDataPath`, one line per rating.
- The walking speed in the game itself is `WalkSpeed` in `server/src/Orthea.Sim/Movement.cs`.
