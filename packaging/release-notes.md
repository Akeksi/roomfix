roomfix as a Windows program: install it, start it from the Start menu.

**Download `roomfix-setup-0.2.3.exe`** and run it. It installs roomfix for your Windows user
(no administrator rights needed) with a Start menu entry. roomfix opens its page in your
browser. Windows may warn that the installer is from an unknown publisher (it is not code
signed): choose "More info", then "Run anyway". Without installing:
`roomfix-0.2.3-portable.zip`, unpack it and run `roomfix.exe`.

**Updating from 0.2.2:** run the new installer. It stops roomfix, replaces it and starts the
correction again; your measurements and saved corrections stay as they are.

You also need [VB-CABLE](https://vb-audio.com/Cable/) (for the CamillaDSP engine) and a
measurement microphone. See the README for the setup.

## New in this version

- **Clean shutdown and tray reliability.** Stopping roomfix now waits until the background
  supervisor has closed so no tray icon is left behind. Switching saved corrections from
  the tray menu runs off the UI thread so the tray stays responsive, and Win32 GDI/icon
  handles are freed on exit.
- **Equalizer APO polarity inversion.** Reversed-polarity speakers and manual polarity
  flips are now exported to Equalizer APO (`Copy: R=-1*R`), matching CamillaDSP.
- **Stronger file, locking, and download safety.** Settings, volume state, and saved
  corrections are written atomically with unique temporary files; supervisor volume pushes
  no longer race with engine reloads; the downloaded CamillaDSP binary is verified against
  its SHA-256 checksum; Windows autostart scripts handle non-ASCII user paths cleanly; and
  loaded measurement files are closed immediately on Windows.
- **Measurement, DSP, and API hardening.** Per-device idle wakeup silence for dual-device
  setups, zero-noise and high-crossover safety guards, faster IFFT speaker polarity check,
  and stricter JSON/header/size validation on the local HTTP APIs.

## What it does

- Measures your speakers (and subwoofer) with one button, computes the room correction,
  time alignment, crossovers and subwoofer integration, and applies it to everything
  Windows plays.
- A background process keeps the correction running, also after a device was switched off
  and on, with its own volume on the keyboard's volume keys and an icon in the notification
  area.
- **Saved corrections**: every applied correction is kept; name the ones you like and switch
  between them without a pause, from the page, the tray icon or the phone.
- **Changes by hand**: level, delay and polarity of each speaker, driver and the subwoofer,
  on top of what was measured.
- **Phone page** (over Tailscale): volume, mute, on/off, source, saved corrections.
- **TV App source**: what the TV's own apps play, from its optical output, through the same
  speakers and correction; or, when the speakers are the TV's own, roomfix adds the
  subwoofer.
