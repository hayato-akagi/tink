# 予約・一斉反映の機構：アニメーション生成用プロンプト

値は config/writer.yaml（preselect）・config/module.yaml・シミュレーション（orf/sim.py）と同じ。

## 1. 構造（シミュレーションのモデルどおり）

| 部品 | 形と寸法 | 動き |
|---|---|---|
| 前腕 | 外径80 mm・内径74 mmの筒。軸方向が前腕の向き | 動かない |
| 関節モジュール ×4 | 直径20 mmの筒。前腕の中心から26 mm、0°・90°・180°・270° | 動かない |
| スリーブ（ドグクラッチ） | 各モジュールの中の筒（外径14.4 mm）。肘側に入力の爪（オレンジ、リングギアで常に回る）、手首側にケースの爪（灰色、固定）。爪はφ1.5の鋼ピン12本 | 軸方向に2.2 mm。肘側＝ON（関節が動く）、手首側＝OFF（関節が固定） |
| シフトフォーク | スリーブの溝をつかむ部品。内側の面にロック用の溝が2つ（OFF用とON用、間隔2.2 mm、深さ0.8 mm） | スリーブと一緒に2.2 mm |
| ロックピン ×4（黄） | 1.6 mm角、長さ2.8 mm。前腕の中心から外へ向けて、モジュールの内側の壁を貫く。ばね0.4 Nで中心側へ引かれる | 半径方向に1.0 mm。外へ押されるとフォークの溝に入り、フォークを止める |
| ラッチのボタン＋ハートカム（灰） | モジュールの内側の縁。先端は中心から13.5 mm（OFF）、15.0 mm（ON） | 押すたびにON/OFFが入れ替わる（離したときに切り替わる） |
| 予約スライダ（青） | ベルクランクでボタンにつながる小さな部品。フォークの端のつめを両側から予約ばねではさむ | ボタンの状態どおりに軸方向へ2.2 mm |
| 予約ばね | スライダとフォークの間。予圧1.2 N | スライダが動いてもフォークがロックされていれば、縮んで力をためる |
| 反映リング（ピンク） | 内径24.8 mm・外径30.4 mm・厚さ2 mmの輪。前腕の中心にある。外周の、各モジュールの手前に深さ1.0 mmの谷 | 中心の周りに約11°回り、ばねで戻る。6.5°回ると谷がロックピンの下に来る |
| 反映プランジャ ×4（ピンク） | モジュールの間（45°・135°・225°・315°）。先端は中心から13.5 mm。45°の斜面がリングの鋼ピン（φ1.5、半径14 mm）を押す | 外へ押されると1 mmあたりリングが4.1°回る。1.6 mmで反映 |
| ターレットと押し棒（青） | 中心の筒。押し棒が半径方向に1本 | 書き込みモーターの正転で45°ずつ回る（8溝のゼネバ、1駅0.07秒）。逆転でカムが押し棒を4 mm突き出す |

**要点：** ノックで動くのは予約スライダだけです。フォークはロックピンで止まっているので、クラッチは変わりません。ロックを外せるのは反映リングだけなので、全部のクラッチが反映の瞬間に一度に切り替わります。

## 2. 動画生成AI向けプロンプト（Sora・Veo・Runway など）

動画生成AIは1回に10〜20秒しか作れないことが多いので、場面ごとに分けています。必要なら場面ごとに生成してつなげてください。文字は崩れやすいので、ラベルは編集で後から入れる方が確実です。

### 共通（各場面の先頭に付ける）
```
Clean technical 3D animation, engineering-explainer style, soft studio lighting, light grey background, semi-transparent outer housing so the inside is visible, no people, no text in the image, smooth slow camera moves, realistic 3D-printed plastic and steel parts.
The object: a robotic forearm, a horizontal cylinder 80 mm in diameter. Inside, four small cylindrical joint modules (20 mm diameter) sit around the axis at 12, 3, 6 and 9 o'clock. In the centre is a blue turret with a single blue push rod pointing outward. Around the turret is a thin flat magenta ring, the "commit ring", with four shallow notches (valleys) on its outer edge. Between the modules are four small magenta plungers. Each module has a small yellow square locking pin that runs radially from the magenta ring outward into the module, a dark grey sliding sleeve (dog clutch) with an orange toothed disc on one side and a grey toothed disc on the other, a grey shift fork holding the sleeve, and a small blue slider linked to the fork by a short coil spring.
Colour code: magenta = commit parts, yellow = locking pins, blue = writer parts, orange = driven input, green glow = clutch engaged (joint moving).
```

### 場面1：動作中のノックではクラッチが動かない（約12秒）
```
Close-up cross-section of one module (the 12 o'clock one) while the forearm is running: the orange input disc spins continuously. The sleeve of the 9 o'clock module glows green and spins with its orange disc (that joint is moving). The 12 o'clock sleeve is still, locked against the grey disc.
The blue turret rotates to face the 12 o'clock module. The blue push rod extends 4 mm and presses a small grey button on the module's inner wall, then retracts; the button stays pushed in (a heart-shaped latch clicks).
Through a linkage, the small blue slider moves 2 mm toward the orange disc. The coil spring between the slider and the grey shift fork visibly compresses. The fork does NOT move: the yellow locking pin is seated in a notch on the fork's inner face, holding it. Highlight the yellow pin with a soft pulse. The 9 o'clock sleeve keeps spinning, undisturbed.
```

### 場面2：反映の手前で待つ（約8秒）
```
Wide view of the cross-section. The blue turret rotates 45 degrees to face one of the magenta plungers between two modules. The push rod pushes the plunger outward a little and stops just before a threshold; the magenta ring rotates only slightly (about 4 degrees). All four yellow pins are still riding on the ring's outer edge, all forks still locked. The green 9 o'clock sleeve still spins.
Then the orange discs slow down and stop: the finger motion has ended.
```

### 場面3：反映：全部が一度に切り替わる（約10秒）
```
The push rod pushes the magenta plunger the last 0.5 mm. Its 45-degree ramp pushes a steel pin on the magenta ring, and the ring rotates to about 7 degrees. A shallow valley in the ring's edge arrives under each of the four yellow pins at the same moment, and all four pins drop 1 mm toward the centre, out of the forks' notches.
Instantly, in all four modules at once, the compressed springs push the forks: the 12 o'clock fork slides 2 mm and its sleeve engages the orange disc (it starts to glow green), while the 9 o'clock fork slides the other way and its sleeve leaves the orange disc and locks into the grey disc (green glow fades). Modules whose slider did not change stay put.
Slow motion on the moment of release, with a subtle synchronised flash on the four pins.
```

### 場面4：ロックし直す（約8秒）
```
The push rod retracts. The magenta plunger slides back and a small spring returns the magenta ring to its rest angle. The ring's outer edge pushes the four yellow pins back outward into the forks' new notches: each fork is locked again in its new position. The orange discs start turning again; now the 12 o'clock joint moves (green) and the 9 o'clock one stays locked.
Final slow orbit around the whole assembly.
```

### 場面5（任意）：仕様の機構との比較（約8秒）
```
Split screen. Left: a simpler design without the yellow locking pins and without the magenta ring: when the push rod presses the button while the orange disc spins, the fork moves immediately and the spinning green sleeve is pulled off the orange disc mid-motion (red warning glow). Right: the design from the previous scenes: the same press only compresses the spring, the spinning sleeve stays engaged until the magenta ring turns.
```

## 3. コード生成AI向けプロンプト（Blender の Python を書かせる）

動画生成AIは、細かい機構の動き（どの部品が動き、どれが止まっているか）を正確に描くのが苦手です。正確さが必要なら、こちらで Blender のスクリプトを作らせる方が確実です。

```
Write a Blender 4.x Python script (bpy only, no add-ons) that builds and keyframes the following mechanism, 24 fps, 1200 frames, units in millimetres, Z = forearm axis (+Z toward the wrist), z = 0 at the push-rod plane, X toward module 0.

Geometry:
- Housing: transparent tube, outer radius 40, inner 37, z from -15 to 10.
- 4 modules at angles a = 0, 90, 180, 270 deg, axis parallel to Z at radius 26: transparent tube radius 10.
  - Sleeve: cylinder radius 7.2, length 6.2, centred at z = -6.9 (OFF). ON = moved 2.2 toward -Z.
  - Input dog disc (orange, spins about the module axis at 2 rev/s while the "power" flag is on): radius 7.4, z -12 to -10.8.
  - Case dog disc (grey, fixed): radius 7.4, z -3.0 to -1.8.
  - Fork: box 1.4 (radial) x 3 (tangential), z -10.5 to 6.2, inner face at module-local radius 8.7 toward the forearm axis; two notches 0.8 deep in that face, at z 3.0 (OFF) and 5.2 (ON). Moves with the sleeve.
  - Preselect slider (blue): box 1.4 x 5.2 x 7.4 at the fork's +Z end; moves 2.2 toward -Z when staged ON. Draw a coil spring between it and the fork's end tab; scale the spring when slider and fork positions differ.
  - Lock pin (yellow): 1.6 x 1.6 x 2.8 box along the radial direction, from radius 15.3 to 18.1 at z = 3 (locked). Unlocked = moved 1.0 toward the axis.
  - Latch button (grey): 3 x 4 x 4 box, inner tip at radius 13.5 (OFF) or 15.0 (ON), z = 0.
- Commit ring (magenta): annulus inner radius 12.4, outer 15.2, z 2 to 4; on its outer edge, for each module angle a, a valley 1.0 deep spanning ring angles a-15.5 to a-5 deg (flat bottom a-14 to a-6.5). The ring rotates +theta about Z.
- 4 plungers (magenta) at 45, 135, 225, 315 deg: 6 x 3 x 3 bars from radius 13.5 outward; when pushed out by d mm, the ring turns 4.1*d deg.
- Turret (blue): tube radius 9.5-11.5 about Z; a 3x3 push rod from radius 4.5 to 12 that can extend to 16.2. The turret turns in 45 deg steps.

Lock rule: a lock pin is down (unlocked) when the ring angle is between 6.5 and 14 deg (ramps 5-6.5 and 14-15.5). While unlocked, each fork moves within 0.1 s to its slider position; otherwise forks do not move. Colour a sleeve green when it is in the ON position.

Timeline:
1. Frames 0-240: power on (module 3's sleeve ON and green, spinning). Turret turns to module 0, push rod extends to 16.2 and back (0.5 s); module 0's button goes to ON; its slider moves 2.2 toward -Z; its spring compresses; fork and sleeve do not move. Then the same for module 3's button (to OFF): its slider moves back, its spring stretches, its fork stays.
2. Frames 240-480: turret turns to the 45 deg plunger; push the plunger to d = 1.1 (ring 4.5 deg, still locked) and hold. Power off at frame 420 (discs stop).
3. Frames 480-720: push to d = 2.7 (ring 11 deg); all four pins drop at ring 6.5 deg; module 0's fork and sleeve move to ON (green), module 3's to OFF.
4. Frames 720-960: push rod retracts, plunger and ring return; pins rise back into the forks' notches. Power on at frame 900: module 0 now spins.
5. Frames 960-1200: slow camera orbit.
Add text objects (Japanese font if available) for each phase: 「予約：ノックしてもクラッチは動かない」「反映の手前で待つ」「反映：ロックピンが外れ、全部が一度に切り替わる」「ロックし直す」. Camera: start looking along -Z at the cross-section from z = +110 slightly tilted, then close-ups.
```
