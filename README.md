# InstaMogger

An iPhone photo editor that brings out muscle definition and leaves your face alone.

Filters like Instagram's Structure sharpen everything: abs, but also pores, pimples and wrinkles. InstaMogger finds the face, the body and the skin first and treats them differently.

| Slider | Does |
| --- | --- |
| Definition | Deepens the shading between muscles and along veins. Body skin only. |
| Shadows | Darker or lighter, the whole photo. The face darkens half as much. |
| Color | Muted to vivid. All the way down is black and white. |
| Warmth | Cooler or warmer, the whole photo. |
| Skin | Clears red spots, evens the tone, takes the blue out of evening light and softens the face a little. |
| Scene | Crisper rocks, trees and clouds. Everything but people. |

- **Looks:** Rugged, Natural, Defined, Shredded, Golden, Moody and Mono are starting points for the sliders, shown on your own photo.
- **Compare:** hold the photo to see the original. Pinch or double-tap to zoom. Double-tap a slider for zero.
- **Save:** adds a new photo at full size, or a before and after. The original is never changed. HDR photos are saved in standard range.
- **Private:** everything runs on the iPhone. No network, no server.

It only strengthens shading that is in the photo. It doesn't reshape the body or draw muscles that aren't there, so side light works far better than flash.

## Install on your iPhone

You need a Mac with Xcode 26, an iPhone with iOS 18 or later, a cable and an Apple ID.

**Once per iPhone**

1. Connect the iPhone to the Mac with the cable, unlock it and tap **Trust** if it asks.
2. On the iPhone, open Settings → Privacy & Security → **Developer Mode**, turn it on and restart. If it isn't listed, open Xcode with the iPhone connected and look again.
3. In Xcode, open Settings → **Accounts** and add your Apple ID.

**Install**

1. Open `InstaMogger.xcodeproj` in Xcode.
2. Select the InstaMogger project, then the InstaMogger target. Under **Signing & Capabilities**, choose your team. If the bundle identifier is taken, change it to one of your own.
3. Pick your iPhone at the top of the window and press **Run** (⌘R). The first time, Xcode may need a few minutes to prepare the iPhone.
4. Only with a free Apple ID: if the iPhone says "Untrusted Developer", open Settings → General → VPN & Device Management, tap your Apple ID and trust it.

You can unplug the iPhone now. The app needs neither the Mac nor a network.

**First edit**

1. Open InstaMogger and choose a photo. It doesn't ask for access to your library, because it only gets the photo you pick.
2. Pick a look, then adjust the sliders.
3. Tap **Save**, then **Save photo** or **Save before and after**. The first time, the iPhone asks if InstaMogger may add to your photos: allow it. If you said no, turn it on in Settings → Apps → InstaMogger → Photos.

**Updates and expiry:** press Run again to install a newer version. The app stops opening when its signature expires: after 7 days with a free Apple ID, after up to a year with a paid developer account. Press Run again to renew it. Saved photos are in your photo library, so they stay.

## How it works

1. Apple's Vision framework finds the person, the face and the shoulders. The shoulder width sets the size of every later step, so close-ups and full-body shots get the same treatment. Someone small in a wide view is outlined again from close up.
2. The person's own skin color is measured, which separates skin from hair, clothes, glasses and jewelry.
3. The photo is split by detail size: pores and hair, veins and spots, gaps between muscles, whole muscle groups. Skin is blurred only with skin, so there are no halos around the body.
4. On the body the middle sizes are strengthened. On the face they are turned down a little, because that is also where wrinkles are.
5. Shape is read mostly from the red channel. Pimples are red, so they hardly show there, but muscle shading does. That is how one can grow while the other goes.

| Folder | Role |
| --- | --- |
| `InstaMogger/Engine/` | Finding the body, the edit itself (`Kernels.swift`), looks |
| `InstaMogger/App/` | The screen, sliders, opening and saving |
| `Tools/` | `looks.sh` tries the looks on a photo on the Mac, `make_icon.swift` draws the icon |

The simulator can't find bodies (Apple's models need a real device), so Definition does nothing there. Judge the result on a phone or with `Tools/looks.sh photo.jpg samples/`.

## License

[MIT](LICENSE). There is no code, model or data from others in here: finding people and faces is built into iOS.
