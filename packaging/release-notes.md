roomfix as a Windows program: install it, start it from the Start menu.

**Download `roomfix-setup-0.2.4.exe`** and run it. It installs roomfix for your Windows user
(no administrator rights needed) with a Start menu entry. roomfix opens its page in your
browser. Windows may warn that the installer is from an unknown publisher (it is not code
signed): choose "More info", then "Run anyway". Without installing:
`roomfix-0.2.4-portable.zip`, unpack it and run `roomfix.exe`.

**Updating from 0.2.3:** run the new installer. It stops roomfix, replaces it and starts the
correction again; your measurements and saved corrections stay as they are.

You also need [VB-CABLE](https://vb-audio.com/Cable/) (for the CamillaDSP engine) and a
measurement microphone. See the README for the setup.

## New in this version

- **Apply & GUI responsiveness fixes.** Fixed `"send a JSON object"` when clicking **Apply
  correction** or **Turn correction off**; buttons now show immediate progress feedback while
  applying or switching corrections; and clicking **Stop** during a measurement or engine
  settling cancels immediately.
- **Sticky toolbar, quick on/off, and version / update check.** The top toolbar stays visible
  while scrolling; the top-right status badge works as a quick **Apply / Turn on** button when
  correction is off, with a **Turn off** button right beside it when on; and the page and tray
  menu display the running version with an on-demand **Check for updates** button.
- **Automatic startup & Windows Startup shortcut with logo.** Starting `roomfix` now
  automatically starts your earlier applied correction and tray icon if not already running.
  Replaced the legacy `roomfix.vbs` startup script with a proper `roomfix.lnk` shortcut with
  the roomfix logo, added **Start correction with Windows** directly in the Result bar and
  the tray icon menu, and made **Turn correction off** pause the supervisor instead of closing
  the tray icon.
- **Refreshed logo & high-DPI installer polish.** Updated the roomfix app and tray icons,
  and improved the Windows installer layout and checkbox rendering on high-DPI displays.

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
