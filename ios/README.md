# HyperLink for iOS

Chat with the models on your own PC, from your phone — at home over
Wi-Fi, and anywhere else over Tailscale. Send photos, upload files and
code, switch models, and turn any Hugging Face GGUF link into a download
plan your PC can actually run.

The app is a client for the HyperNix **T1 API** (`hypernix.t1api`,
T1 v1.2.26.12.0.1). It has no model of its own and never will: inference
happens on the machine with the GPU, which is the whole point.

---

## What it does

| | |
|---|---|
| **Chat** | Streaming replies, token by token. Conversations live on the PC, so one thread continues across your phone, iPad and desktop. |
| **Photos** | Send a picture to a vision model. The server inlines it as a data URL; the projector a VLM needs is handled for you. |
| **Files and code** | Attach a source file and the server puts it in the model's context as a fenced block, filename and all. Replies render code as code, with a copy button. |
| **Models** | See every model loaded on the PC — the HyperNix runner's and LM Studio's — in the Models tab and the chat's menu, and pick which one answers. |
| **Your account** | Sign in once (Settings ▸ Account) after pairing, a T1 key or the local network, and your chats belong to your account rather than to one device. |
| **Signed prompts** | Each send, resend and edit is signed with who sent it and when Send was pressed, after a four-second check that the server is answering. |
| **The ring** | Beside the message box: how much of the model's context the chat uses, and your usage allowance — or the GPU or CPU load when there is none. |
| **Documents** | Ask for a file ("a Markdown document I can download") and the reply offers it to save or share. |
| **Hugging Face** | Paste a model page, a direct download link, or both. Split GGUFs are expanded to the full set of parts; vision projectors are included; a mismatch between the two links is reported rather than guessed at. |
| **Away from home** | The app tries every address the server advertises, Tailscale first, and keeps the one that answers. Nothing to switch when you leave the house. |
| **On the iPhone** | Search Hugging Face, check a model fits this phone, download it and chat with it with no PC at all (the *On iPhone* tab). |
| **ExecuTorch** | Built in (iPhone and iPad). Run a `.pte` language model with its tokenizer, or fine-tune a trainable `.pte` on your own text, on the phone. See [On-device ExecuTorch](../wiki/HyperLink-OnDevice.md#executorch-built-in). |
| **Siri and CarPlay** | Ask a question, load a model, read a chat or send a message without opening the app — see [Siri](#siri). CarPlay shows your chats and takes dictation. |

---

## Siri

HyperLink's four intents use App Intents. None of them opens the app,
because asking from a car dock or a lock screen is the point. Chats and
models are App Intents entities (`ChatEntity` and `ModelEntity`), each
with a query that asks the paired server. That is what lets a phrase
name one: Siri can only hear an entity or an enum inside a sentence,
never a free-form string.

| Say | Does |
|---|---|
| "Ask HyperLink", "Talk to HyperLink" | Asks for the question, then speaks the reply |
| "Load ‹model› in HyperLink", "Switch HyperLink to ‹model›" | Loads that model on the PC |
| "Read ‹chat› in HyperLink", "Read me the HyperLink chat" | Reads a chat's latest messages, or the most recent chat's |
| "Send a message to ‹chat› in HyperLink", "Send a message in HyperLink" | Asks what to send, sends it to that chat (or the most recent one), and speaks the reply. With no chat to send to, it starts one called "Siri" |

**Say "Ask HyperLink", then the question.** Siri can only hear a chat
or a model inside a sentence, never free text. "Ask HyperLink what's the
weather" in one breath is heard as a request HyperLink never registered,
and Siri answers *"Sorry, HyperLink hasn't added support for that with
Siri."* Say "Ask HyperLink" (or "Talk to HyperLink"), wait for *"What
would you like to ask?"*, then ask.

Models are named the way they are said: `gemma-4-e2b-it-Q4_K_M.gguf` is
"Gemma 4 E2B". The quantisation, the file format and a trailing "it",
"instruct" or "chat" are left out, and the fuller forms are accepted
too.

The app updates Siri's list of names (`updateAppShortcutParameters()`)
whenever it refreshes chats or models. A chat or model created since the
app last refreshed is not a name Siri knows yet. Open the app once, or
use the phrase without a name.

If Siri still says HyperLink hasn't added support:
- **Open the app once after installing or updating it.** iOS registers
  an app's Siri phrases when it first runs.
- **Check Siri may use HyperLink**, in Settings › Apps › HyperLink ›
  Siri.
- **Use English.** The phrases are English only, so Siri set to another
  language will not match them.
- **Check the app appears in Shortcuts.** Search for "HyperLink" when
  adding an action. If it is missing there too, iOS has not registered
  the app's intents at all and the phrasing is not the cause. Reinstall
  the app, open it once, and try again.

---

## Getting it on your phone

### 1. On the PC

```bash
pip install "hypernix[t1api]"
export T1_LMSTUDIO_URL=http://localhost:1234     # where LM Studio is
uvicorn "hypernix.t1api:create_app" --factory --host 0.0.0.0 --port 8000
```

In another terminal:

```bash
waiter hyperlink pair --label "my iPhone"
```

That prints a six-character code and the addresses the PC answers on.
The code is single-use and lasts ten minutes.

Check LM Studio is actually visible to the server first if you want to
save a step:

```bash
waiter lmstudio status
```

### 2. On the phone

Install the IPA (below), open it, and type in the address and the code.
That is the whole setup — the app asks the server for its other
addresses during pairing, so you never type a Tailscale name.

### Signing in without a pairing code

Pairing needs someone at the PC, because minting a code is an admin
operation. When the PC is not to hand — or a code expired mid-setup —
switch the pairing screen to **T2S key** and paste one instead:

```bash
gkey create -v v2short --scopes read,write
```

A T2S key is 26 typeable characters plus a prefix, deliberately limited
to reading and non-admin writing, which is what makes it safe to type
into a phone. Paste it exactly as printed: it is case-sensitive and
contains punctuation, and the app does not "clean it up" the way it
normalises a pairing code.

Two differences from pairing. The key is the credential, so there is no
device record on the server and the phone will not appear in `waiter
hyperlink devices`. And signing out just forgets the key — to cut off a
lost phone, revoke the key on the PC with `gkey revoke <key-id>`, which
kills it in both its T2S and T1 spellings.

A T2S key can never mint pairing codes for other phones. That is a
property of the format, not a permission you can grant it.

### 3. Away from home

Install [Tailscale](https://tailscale.com) on both the PC and the phone
and sign both into the same tailnet. Nothing in the app changes: the
Tailscale address is already in its list. The app asks every address
at once and keeps whichever answers first, so it switches within a few
seconds of the LAN address going away, and asks again when the phone
changes network. Plain HTTP to Tailscale addresses (100.64.0.0/10 and
fd7a:115c:a1e0::/48) is allowed, so this works even when MagicDNS is not
resolving on the phone.

---

## Installing the IPA

Every release attaches `HyperLink-<version>.ipa`
([Releases](https://github.com/trail-b1az3r/hypernix-pip/releases)),
and every CI run uploads one as a build artifact.

The IPA is **unsigned** unless the release was built with signing
secrets. Three ways to install it:

* **Sideloadly** or **AltStore** — sign with your own Apple ID and
  install over USB or Wi-Fi. A free Apple ID works; the app expires
  after seven days and is refreshed by re-signing.
* **Xcode** — open `ios/HyperLink.xcodeproj` (after generating it, see
  below), pick your own team under Signing & Capabilities, and run on a
  connected device.
* **An Apple Developer account** — set the repository secrets listed
  below and CI produces a properly signed, distributable build.

## On a Mac (paused until 0.73.2)

> **Paused until 0.73.2.** Releases do not include the DMGs yet. The build
> below is in place and can be run by hand (the `macos` workflow, or
> `ios/scripts/make_macos_dmg.sh` on a Mac).

From 0.73.2, each release also carries HyperLink for the Mac: the same app
built with Mac Catalyst, for macOS 15 or newer.

* `HyperLink-<version>-macos-apple-silicon.dmg` — M-series Macs
* `HyperLink-<version>-macos-intel.dmg` — Intel Macs

Open the DMG and drag HyperLink to Applications. It is ad hoc signed, not
notarised (there is no Apple Developer identity in CI), so the first time
Control-click the app and choose **Open**, or allow it under System
Settings › Privacy & Security. Check it against `SHA256SUMS.macos`.

On-device models are iPhone-only: the Mac build has no local llama.cpp
engine, and on a Mac the HyperNix server is the thing to run models with.
CarPlay is iPhone-only too.

Build one yourself with `ios/scripts/make_macos_dmg.sh arm64 <version>`
(or `x86_64`); `.github/workflows/macos.yml` builds both.

---

## Building it yourself

Requirements: macOS, Xcode 16 or newer (developed against **Xcode 27
beta 5** and the iOS 27 SDK), and [XcodeGen](https://github.com/yonaskolb/XcodeGen).

```bash
brew install xcodegen
cd ios
python3 scripts/prepare_project.py    # decides what goes in the spec
xcodegen generate --spec project.generated.yml
open HyperLink.xcodeproj
```

The `.xcodeproj` is generated rather than committed: a `pbxproj` is a
merge-conflict machine, and CI has to build from a clean checkout
without anyone having opened Xcode. `ios/project.yml` is the source of
truth — edit that, not the generated project or `project.generated.yml`.

**`prepare_project.py` is not optional.** It looks at whether
`vendor/llama.xcframework` exists and writes `project.generated.yml`
either with the framework dependency or without it, plus the matching
`HNX_LOCAL_LLAMA` flag. XcodeGen cannot make that call itself — its
`optional: true` sets weak *linking*, not "skip when the file is
absent", so a spec that always names the framework fails to build on a
checkout that has not built the engine:

```
error: There is no XCFramework found at '.../ios/vendor/llama.xcframework'
```

Generating straight from `project.yml` gives you a project with **no**
inference engine and no way to gain one, which builds but never runs a
model.

Command line:

```bash
cd ios
python3 scripts/prepare_project.py
xcodegen generate --spec project.generated.yml
xcodebuild test -project HyperLink.xcodeproj -scheme HyperLink \
  -destination 'platform=iOS Simulator,name=iPhone 16' CODE_SIGNING_ALLOWED=NO
```

### On-device inference

```bash
cd ios
./scripts/build_llama_xcframework.sh   # 15-25 minutes, macOS + Xcode
python3 scripts/prepare_project.py     # picks it up
xcodegen generate --spec project.generated.yml
```

`scripts/prepare_project.py --check` says which of the two builds you
would get without changing anything. See
[wiki/HyperLink-OnDevice.md](../wiki/HyperLink-OnDevice.md).

### Deployment target

iOS **18.0**, and the app is developed and tested against the iOS 27
SDK. Nothing in it needs an API newer than 18, and a lower floor means
the same IPA installs on a phone that has not taken the beta —
"works on iOS 27 and newer" is satisfied by a target that also works on
18, and the reverse is not true. Raise
`options.deploymentTarget.iOS` in `project.yml` if you want to use
something newer.

### CI signing secrets

Set all four and `.github/workflows/ios.yml` produces a signed IPA
instead of an unsigned one. Leave them unset and the build still works.

| Secret | What it is |
|---|---|
| `IOS_DIST_CERTIFICATE_P12` | Base64 of your `.p12` distribution certificate |
| `IOS_DIST_CERTIFICATE_PASSWORD` | Its password |
| `IOS_PROVISIONING_PROFILE` | Base64 of the `.mobileprovision` |
| `IOS_WIDGET_PROVISIONING_PROFILE` | Base64 of the profile for the Live Activity extension, whose bundle ID is the app's with `.widgets` on the end. Without it a signed build cannot sign the extension |
| `IOS_TEAM_ID` | Your ten-character Apple team ID |
| `IOS_EXPORT_METHOD` | Optional — `ad-hoc` (default), `development`, `app-store`, `enterprise` |

---

## How it is put together

```
Sources/
  HyperLinkApp.swift        the App entry point
  CarPlay/                  the CarPlay scene: chat list, dictation, replies
  Intents/                  Siri: the four App Intents and their entities
  Models/APITypes.swift     the wire types, mirroring t1api/schemas.py
  Networking/
    HyperLinkClient.swift   one actor; endpoint failover lives here
    SSEStream.swift         the streaming chat frames
    TokenStore.swift        the device token, in the Keychain
    AdminCredentialStore.swift  admin credentials, forgotten on restart
    ServerIdentity.swift    is this the machine I paired with?
    AddressAdvice.swift     the addresses that cannot work, and why
  OnDevice/                 on-iPhone models: search, fit, download, llama.cpp
  Store/AppState.swift      one @Observable object, on the main actor
  Theme/                    the themes and motion
  Views/                    SwiftUI, one file per screen
scripts/
  app_version.py            the marketing version, from the T1 API's
  make_appicon.py           the app icon, from assets/logo-new
```

The icon is generated, not hand-placed: run
`python ios/scripts/make_appicon.py` after changing the mark, and
`tests/ios/test_ios_appicon.py` checks the committed PNGs still match what
the script would write and that the geometry still matches
`hypernix-icon.svg`.

Four decisions worth knowing before changing anything:

**Endpoint failover, not network detection.** The phone cannot reliably
know which network it is on, and asking iOS is racy. So the client keeps
a *list* of addresses in the order the server ranked them, tries them in
turn, and remembers the one that worked. A 404 stops failover (that
address is clearly a server); only a transport failure moves on.

**The streaming task belongs to the state, not the view.** A reply
arrives over several seconds and has to survive the user scrolling,
rotating, or switching tabs — none of which a view's lifetime does.
`AppState` owns the `Task`, which is also what makes cancellation
possible.

**Partial answers are the server's problem, and it handles them.** When
the connection drops mid-reply the server persists what it streamed, so
the app reloads history instead of keeping a half-message that exists
only on the phone and would vanish on the next refresh.

**A server's identity is its fingerprint, never its name.** The app
reaches its server at whichever address answers first, and addresses
move — a DHCP lease is reassigned, a tailnet name is transferred — so
the app can end up talking to a different machine at an address it knows.
Comparing the *name* would catch none of that: names are advertised in
the clear and anything on the network can claim one. The server reports
a fingerprint derived from a random seed it keeps to itself; the app
pins it at pairing time and re-checks on every reconnection. See
`ServerIdentity.swift` and, on the server, `hypernix.hyperlink.identity`.
`hypernix-t1 status` prints the same value in the same grouping, so the
two can be compared by eye.

---

## Privacy

The app talks to one server: yours. There is no HyperNix cloud, no
telemetry, and no third party in the path. Conversations, images and
files are stored on your own machine, under `~/.hypernix/`.

The device token is a bearer credential for your PC. It is kept in the
Keychain with `kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly`, so it
never rides an iCloud backup to another device — a token identifies one
physical phone to the server, and revoking it should revoke exactly one
phone. Unpair from **Server → Unpair this device**, or from the PC with
`waiter hyperlink unpair <device_id>`.

An **admin credential** is treated differently, because it is a
different thing: a device token is scoped and revocable from the PC,
while an admin credential mints pairing codes, reads the audit log and
stops training runs. It is forgotten every time HyperLink restarts
unless you turn that off in **Server → Administration**, stored
`WhenUnlockedThisDeviceOnly` (nothing needs it behind a lock screen),
keyed on the server's fingerprint rather than its name, and never
logged or printed. Turning the switch off deletes what is stored
immediately rather than at the next launch.
