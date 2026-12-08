# 予約・一斉反映の機構：アニメーション生成用プロンプト

値は config/writer.yaml（preselect）と config/module.yaml から取っています。形と動きは orf/preselect_mech.py と cad/build_preselect.py（2026-12-08 に作り直したもの）と同じです。
正確な動きは viz/web/parts.html で見られます。動きはモーターの角度から計算したもので、確かめたコマでは干渉と支えを CAD で確かめています。

## 1. 構造

| 部品 | 形と寸法 | 支え・案内 | 動き |
|---|---|---|---|
| 前腕の外筒 | 内径74 mm の筒 | — | 動かない |
| 面2の隔壁（灰、半透明） | 中心の円板（半径11.7〜15.9 mm、z 6.1〜7.6）。下へ、リングの軸（半径12.3）、リングを受けるつめ4つ、ロックピンの案内の壁（2枚ずつ）、プランジャのトンネル4つ。外筒へ腕4本 | 外筒 | 動かない |
| 関節モジュール ×4 | 直径20 mm の筒。前腕の中心から26 mm、0°・90°・180°・270° | 面の板 | 動かない |
| スリーブ（ドグクラッチ） | 外径14.4 mm、長さ5.6 mm。両端に爪の穴12、中央にフォークの溝 | モジュールの軸 | 軸方向に2.2 mm。手首側（z +）= OFF（ケースの爪）、肘側 = ON（入力の爪。回る） |
| シフトフォーク | スリーブの溝に入る半円の腕、モジュールの壁に沿う板、ボタンの上の「ロックの台」。台の外向き（前腕の中心向き）の面に溝2つ（OFF と ON、間隔2.2 mm、深さ0.8 mm、壁は30°の傾き）。上へ軸とつめ | モジュールの壁、スリーブの溝 | スリーブと一緒に2.2 mm |
| 予約スライダ（青） ×4 | フォークの台の上のかご（z 11〜18.6）。中に予約ばね2本が、フォークのつめを上下からはさむ | モジュールの壁、フォークの軸 | ボタンが ON なら −2.2 mm（ベルクランクの比 2.2/1.5、仕様） |
| ラッチのボタン ×4 | 4×4×3 mm。先端は中心から13.5 mm（OFF）・15.0 mm（ON）、底16.2 mm | モジュールの穴 | 押し棒で押される。離すとハートカムで ON/OFF が入れ替わる |
| ロックピン（黄） ×4 | 1.6 mm 角、長さ4.1 mm、z 4.4〜6.0。先は溝と同じ30°のくさび。内側の端の下に足（φ1.0、下向き） | 隔壁の案内の壁、モジュールの壁の穴、足はリングの溝 | 径方向に1.0 mm。外にあるときはフォークの溝に0.8 mm 入ってフォークを止める |
| 反映リング（ピンク） | 内径24.8・外径31.2 mm、厚さ2 mm（z 2.3〜4.3）。反映の位置の4か所に外へ張り出し（半径17.4）。そこに窓（プランジャのピンが入る）。上面に溝4本（ロックピンの足）。戻しばねのつめ | 隔壁の軸（すきま0.1）、下はつめ4つ | 中心の周りに 0〜13.5° 回る。ばねで戻る |
| 反映プランジャ（ピンク） ×4 | モジュールの間（45°・135°・225°・315°）。3×3 mm の棒、内側の端は中心から13.5 mm。横の耳に鋼のピン φ1.5 が立ち、上へ伸びてリングの窓に入る。外の端の頭と途中のつばが止め | 隔壁のトンネル | 外へ 0〜2.7 mm。1 mm でリングが 5.0° 回る（窓の縁の形がこの関係になるように作ってある） |
| ターレット・カム・押し棒（青） | 中心のカップ（半径9.5〜11.5）。中のカムが、押し棒（3×3 mm）の平らな端を押す。押し棒の先は0.5 mm ばねで逃げる | カップの溝 | 正転でターレットが45°ずつ回る（8溝のゼネバ）。逆転でカムが押し棒を最大4.5 mm 押す |

**要点**

- ロックピンは、リング上面の溝が内向きにも外向きにも押します。ばねで支えていないので、勝手に抜けません。リングが回らない限り、フォークは動けません。
- リングを回せるのは、反映プランジャのピンが窓の縁を押したときだけです。
- 手前まで押して待つとき（行程1.1 mm、リング5.5°）は、溝がまだ平らな所にあります。押し棒に +0.3 mm の誤差があっても、ロックピンは溝に全部入ったままです。
- 残りを押すと、リングは 7.2° から 11.0° の間で4本のロックピンを一度に1.0 mm 下げます。放されたフォークは、予約ばねで予約の側へ動きます。
- 押し棒が戻るとリングもばねで戻り、溝がロックピンをフォークの新しい溝へ押し戻します。

## 2. 動画生成AI向けプロンプト（Sora・Veo・Runway など）

動画生成AIは1回に10〜20秒しか作れないことが多いので、場面ごとに分けています。日本語のラベルは、編集で後から入れてください。動画生成AIは「どの部品が止まっているか」を取り違えやすいので、正確さが要るときは 3. の方法か parts.html の画面録画を使ってください。

### 共通（各場面の先頭に付ける）
```
Clean technical 3D animation, engineering-explainer style, soft studio lighting, light grey background, no people, no text in the image, slow smooth camera, realistic 3D-printed plastic and steel parts.
The object: the inside of a robotic forearm, a horizontal cylinder 80 mm across. Four small cylindrical joint modules (20 mm across, semi-transparent grey shells) sit around the axis at 12, 3, 6 and 9 o'clock. A fixed semi-transparent grey bulkhead disc sits in the centre, with small guide walls and four rectangular guide tunnels pointing diagonally between the modules. Under it a thin flat magenta ring, the "commit ring", rides on the bulkhead's round hub; it has four bulges on its rim, each with a window, and four short curved grooves on its top face. In each diagonal tunnel slides a small magenta bar, the "plunger", carrying a vertical steel pin that pokes up into the ring's window. In front of each module a small yellow square pin, the "lock pin", lies radially in the bulkhead's guide; a small peg under its inner end sits in one of the ring's grooves, and its wedge-shaped outer tip goes through a hole in the module shell into a notch of a grey sliding block, the "shift fork". In the middle, a blue cup with a blue push rod that can point at any module or at any plunger.
Colour code: magenta = commit parts, yellow = lock pins, blue = writer parts, orange = driven input, green glow = clutch engaged (joint moving).
```

### 場面1：動作中のノックではクラッチが動かない（約12秒）
```
Cut-away close-up of the 12 o'clock module while the forearm runs: at its far end an orange toothed disc spins. In the 9 o'clock module the sleeve glows green and spins with its orange disc (that joint is moving).
The blue cup turns to face the 12 o'clock module. The push rod slides out 4 mm and presses a small grey button in the module shell, then slides back; the button stays half in (a latch clicks).
Inside the module a small blue cage, the "preselect slider", slides 2 mm along the module axis. Two tiny coil springs inside the cage visibly compress against a tab on the grey shift fork. The fork does NOT move: the yellow lock pin's wedge tip sits in a notch of the fork. Pulse the yellow pin softly. The green sleeve of the 9 o'clock module keeps spinning, undisturbed.
```

### 場面2：反映の手前で待つ（約8秒）
```
View from above the magenta ring. The blue cup turns 45 degrees to face one of the diagonal magenta plungers. The push rod pushes the plunger outward about 1 mm; its steel pin presses the edge of the ring's window and the ring turns a few degrees. The four yellow lock pins do not move at all: their pegs are still in the flat part of the curved grooves. The green 9 o'clock sleeve still spins.
Then the orange discs slow down and stop: the finger motion has ended.
```

### 場面3：反映：全部が一度に切り替わる（約10秒）
```
The push rod pushes the plunger the rest of the way (to 2.7 mm). The ring turns further, to about 13 degrees. Between 7 and 11 degrees the curved grooves on the ring's top face pull all four yellow pins 1 mm toward the centre at the same moment, out of the forks' notches.
Instantly, in all four modules at once, the compressed springs push the freed forks: the 12 o'clock fork and sleeve slide 2 mm toward the orange disc and engage it (green glow), while the 9 o'clock fork slides the other way and its sleeve leaves the orange disc and locks into the grey disc (green fades). Modules whose slider did not move stay put.
Slow motion on the moment the four pins drop, with a subtle synchronised flash on them.
```

### 場面4：ロックし直す（約8秒）
```
The push rod retracts. A small coil spring between a tab on the ring and a post on the bulkhead turns the magenta ring back; the plunger slides back in its tunnel. The curved grooves push the four yellow pins back outward, into the forks' other notches: each fork is locked again in its new position. The orange discs start turning again; now the 12 o'clock joint moves (green) and the 9 o'clock one stays still.
Final slow orbit around the whole assembly.
```

### 場面5（任意）：仕様の機構との比較（約8秒）
```
Split screen. Left: a simpler design without yellow lock pins and without the magenta ring: when the push rod presses the button while the orange disc spins, the fork moves immediately and the spinning green sleeve is pulled off the orange disc mid-motion (red warning glow). Right: the design from the previous scenes: the same press only compresses the springs in the blue cage, and the spinning sleeve stays engaged until the magenta ring turns.
```

## 3. 正確な映像を作る方法

1. **parts.html か、シミュレーションの再生（index.html#preselect の「予約・反映の部品」の視点）を画面録画する（いちばん確実）。** 再生のほうは、指・腱・動力モーターと一緒に同じ部品が動きます。 動きは計算どおりで、干渉も確かめてあります。「ABD の中（断面）」「ロックピンとフォーク」「反映リング（上から）」の視点と、0.25× の速さで録画してください。
2. **Blender で作る。** 部品は cad/out/preselect/*.stl です（STEP もあります）。各コマの位置は viz/web/parts/anim.json にあります。次のプロンプトで、コード生成AIに読み込み用のスクリプトを書かせてください。

```
Write a Blender 4.x Python script (bpy only) that builds an animation from these files:
- STL meshes in a folder, one per part, in millimetres, each in its own local frame.
- manifest.json: "instances" is a list of {name, part, rgba, group}; import part "<part>.stl" once per instance (linked duplicates), material from rgba (alpha < 1 = transparent).
- anim.json: fps, n (frames), "movers" (instance names), "pose" = base64 of little-endian float32, shape [n][len(movers)][4] = (x, y, z, rz_deg); "fixed" = {name: [x, y, z, rz_deg]}; "springs" = base64 float32 [n][n_springs][7] = (x0, y0, z0, x1, y1, z1, radius); "state" = per-frame dicts with "text", "staged", "active".
Placement: world = translate(x, y, z) * rotate_z(rz) * local. Units mm (scale the scene by 0.001 or set unit scale).
Keyframe every mover on every frame (location and rotation_euler.z, constant interpolation). Draw each spring as a curve helix (7 turns) between its end points, rebuilt per frame with a frame-change handler. Colour the instances named sleeve_<j> green (#1f9d4c) on frames where state.active[j] is true.
Add a text object that shows state.text for each frame (Japanese font path as a variable at the top). Camera: three cameras (overview from (55, -95, 80) mm looking at the origin; section of module 0 from (26, -70, 20) looking at (24, 0, 4); top view of the ring from (8, -2, 95) looking at (8, 8, 2)) and a boolean-cut option that cuts the module-0 instances and "plate" with the half space y < 0.
```
