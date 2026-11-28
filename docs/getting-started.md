# Getting started on Windows (no experience needed)

This guide takes you from nothing to walking around the Frozen Ford. It takes about 30 to 60 minutes, and most of that is waiting for Unity to download. You don't need any programming tools.

## 1. Install Unity Hub and Unity 6

Unity Hub is a small launcher that installs and opens Unity versions.

1. Go to <https://unity.com/download> and download **Unity Hub** for Windows. Run the installer and accept the defaults.
2. Open Unity Hub. It asks you to **sign in**. Create a free Unity account if you don't have one. If it asks about a licence, choose the free **Personal** licence.
3. In Unity Hub, click **Installs** on the left, then **Install Editor**.
4. Pick the newest **Unity 6** version marked **LTS** (its number starts with `6000.`). Click **Install**.
5. When it asks which modules to add, you can untick everything. Windows support is always included. Click **Install** and wait. The download is a few gigabytes.

## 2. Get the game project

You need the `client` folder from the repository on your computer.

- **If Claude copied it for you,** it's in the folder Claude named, for example `Desktop\OrtheaNew\client`. Skip to step 3.
- **Otherwise,** sign in to GitHub in your browser and open
  <https://github.com/istnuk-commits/OrtheaNew/archive/refs/heads/milestone-0-spike.zip>.
  This downloads a ZIP file. Right-click it, choose **Extract All…**, and extract it somewhere easy, such as your Desktop. Inside you'll find a `client` folder.

## 3. Open the project in Unity

1. In Unity Hub, click **Projects** on the left.
2. Click the small arrow next to **Add** (top right) and choose **Add project from disk**.
3. Select the **`client`** folder itself, not the folder above it, and click **Select Folder** (or **Add Project**).
4. The project appears in the list. If there's a warning about the editor version, click the version shown and pick the Unity 6 you installed.
5. Click the project to open it. **The first time takes a few minutes** while Unity prepares the project. If it asks whether to "Continue" or upgrade the project, choose to continue.

## 4. Press Play

1. Unity opens with an empty scene. That's expected, because the game builds itself when it starts.
2. Click the **▶ Play** button at the top centre of the Unity window.
3. A small menu appears in the top-left of the Game view.
   - Type a **character name**.
   - Choose **Human**, **Troll** or **Skeleton**.
   - Click **Host a world on this computer and play**.
4. Click once inside the Game view so it receives your keyboard.

## 5. What you should see

- A dark, foggy winter world made of simple shapes. This is a placeholder, and the real art comes later.
- Your character is a capsule with your name above it. Move with **W A S D** or the arrow keys, and attack with **Space**.
- The box in the top-left shows your zone, its PvP rule, your health, the in-game day and time, and the **fully simulated zones**.
- Walk east (D). You leave the pale village (Hearthfield Ford), pass the dark forest (Oldroot Edge), reach the black lake (Blackmere) with its fish, and then the grey ridge (Rimeback Ridge) where wolves, deer and **Old Grimmfang** live. Watch the list of simulated zones change as you go.
- As a human in the monster forest, or a Troll or Skeleton in the human village, the guards hurt you. If your health runs out, you wake up back at your start.
- Press **▶ Play** again to stop. Press it once more and choose **Host a world…** again. Your character, the fish and Grimmfang's scars are exactly where you left them.

## If something goes wrong

- **Red errors in the Console window at the bottom:** copy the first red line and send it to Claude.
- **"Port 9050 is busy":** a dedicated server is already running on this computer. Close it, or click **Join the server…** instead.
- **Windows Firewall asks about Unity:** click **Allow**. The game talks to itself over the network, even on one computer.
- **Nothing happens when you press keys:** click inside the Game view first.
