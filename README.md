# video-to-vrma v0.2.0 (experimental)

ブラウザのカメラやネットワーク映像から人の動作を抽出してVRMA（VRM Animation 1.0）を生成する，モデル常駐型の独立サーバです．LLMは使用しません．VRM-Motion-APIの第3バックエンドとして利用することを想定しています．

## 構成

```
browser Camera -> WebSocket/JPEG ─┐
camera / video -> SRT, RTSP, RTP -> FFmpeg ─┴─> RF-DETR Nano
  -> InstantHMR medium-commercial (ONNX CUDA) -> MHR70 landmarks
  -> geometric retargeting -> VRMA chunks (SSE) / completed VRMA
```

- 出力1人・1セッション．720p，30 FPS（設定可能），人物検出は原則3フレームごと．最大4候補から推定奥行きが近い人物を選択します．
- 最新フレーム優先．処理に追いつかないフレームを破棄．映像を保存しません．
- 0.5秒単位の独立したVRMAをSSE配信．チャンクの最後の姿勢と次の最初の姿勢を共有します．各チャンクの時間は0から始まり，SSEのstart/endが録画内の時間を表します．
- 各ボーンのクォータニオンと腰位置もJSONで取得できます（ポーリング）．
- ネットワーク映像切断時は自動再接続．ブラウザカメラは「カメラを再接続」で同じセッションに戻れます．再接続した場合は録画時間から切断期間を除き，discontinuityを通知します．人物不在のフレームでは直前の姿勢を保持します．
- 録画は最大600秒，直近1セッションをメモリに保持．無制限ストリーミングは録画なしで可能．新規開始で前の録画は失われます．
- WebUIの入力映像とVRMプレビュー．標準アバターMiloを自動表示し，利用者のVRMに変更することもできます．ビルド時にMiloとJSを用意し，起動後のブラウザはCDN不要．

## 起動（Linux x86_64 + NVIDIA）

Docker Compose v2，NVIDIA Container Toolkit，GPUドライバ（CUDA 12.8に対応），OpenSSL，Makeを用意します．初回ビルドとモデル取得にはインターネット接続が必要です．

```sh
make init
# 必要に応じて .env を編集
# CAPTURE_GPU=1 など．NVIDIA GPUの番号またはUUID
# CAPTURE_BIND_IP=192.168.1.10 など，映像受信に使うサーバのLAN IP
make up
make logs
```

既定のREST APIは127.0.0.1:28004です．映像受信ポートも既定では127.0.0.1:9001/UDPのみです．別PCから送る場合はサーバのLAN IPを `CAPTURE_BIND_IP` に設定し，ファイアウォールで送信元を限定してください．SRT受信は既定で暗号化なしです．信頼できないネットワークではSRTのpassphraseやVPNを使用し，APIはTLSで保護してください．

モデルを初めて読み込むときはHugging FaceとRF-DETRの配布元から取得します．取得したモデルはComposeボリュームに保持します．`CAPTURE_DEVICE=tensorrt` は追加依存の `tensorrt-cu12==10.15.*` のインストールが必要です（標準イメージはCUDAのみ）．`CAPTURE_MODEL=medium` 等は非商用モデルのため，`ALLOW_NONCOMMERCIAL=1` が必要です．

```sh
BASE=http://127.0.0.1:28004
KEY=$(sed -n 's/^CAPTURE_API_KEY=//p' .env)
curl -fsS -H "Authorization: Bearer $KEY" "$BASE/v1/motions/captures/health"
```

`ready:true` になったら準備完了です．失敗時は `make logs` を確認してください．WebUIは http://127.0.0.1:28004/capture-ui です．別PCから見る場合はSSHでローカルポート転送できます．

## ブラウザのCamera入力（v0.1.3）

1. WebUI http://127.0.0.1:28004/capture-ui を開き，APIキーを入力して「接続を確認」．
2. 映像ソースとして `Camera`（既定）を選びます．複数のカメラがある場合は「カメラ一覧」を押し，ブラウザの許可ダイアログに応答してデバイスを選択します．
3. FPSなどを設定して「開始」を押し，カメラを許可します．FFmpegによる手動送信は不要です．
4. 「停止」でカメラを解放し，録画を有効にしていれば終了後にVRMAを保存できます．

CameraはWebUIを開いているPCのカメラです．サーバに接続されたUSBカメラを直接開く機能ではありません．ブラウザの制約により，HTTPSまたはlocalhostでのみ使用できます．遠隔PCではSSHポート転送（`ssh -N -L 28004:127.0.0.1:28004 user@SERVER_IP`）またはHTTPS/WSSを使用してください．

既存の `camera` というSRTソースIDは互換性のため変更せず，WebUI上で `SRT-stream` と表示します．登録したRTSP/RTPソースはそれぞれ `RTSP-stream` / `RTP-stream` と表示します．同種ソースを複数登録すると名前を付記します．

JPEGをWebSocketのバイナリメッセージで送信し，サーバのACKを受けてから次のフレームを送ります．最大2 MiB/フレーム，最大1920x1080のJPEGを受け付け，1280x720へアスペクト比を保持して変換します．既存の最新フレーム優先方式を共用します．音声は取得しません．設定FPSは上限目標であり，実効FPSはカメラ・通信・処理速度に依存します．

WebUIを再読み込みした場合はAPIキーを入力して「接続を確認」すると，既存セッションに再接続できます．Cameraセッションは「カメラを再接続」で映像送信を再開できます．既存セッションを停止・保存することも可能です．ブラウザを閉じてもサーバのセッションは終了しません．最大秒数（既定300秒）は映像待ち時間を含みます．

## SRT送信例

WebUIで `SRT-stream` を選択してキャプチャを開始してから，送信PCで実行します．初回の受信待ちには10秒の無映像タイムアウトを適用しません（セッションの最大秒数は引き続き有効）．受信後に10秒間無映像の場合やFFmpeg終了時は再接続します．FFmpegのエラーは `make logs` で確認できます．認証情報を含む入力URLがログに出る場合があるので，ログの共有前に秘匿情報を除去してください．`SERVER_IP` は映像受信用LAN IPに置き換えてください．

Linux USBカメラ：

```sh
ffmpeg -f v4l2 -framerate 30 -video_size 1280x720 -i /dev/video0 \
  -an -c:v libx264 -preset ultrafast -tune zerolatency -g 30 \
  -pix_fmt yuv420p -f mpegts 'srt://SERVER_IP:9001?mode=caller&latency=120000'
```

動画ファイルを実時間で送信：

```sh
ffmpeg -re -i input.mp4 -an -vf 'scale=1280:720,fps=30' \
  -c:v libx264 -preset ultrafast -tune zerolatency -g 30 \
  -pix_fmt yuv420p -f mpegts 'srt://SERVER_IP:9001?mode=caller&latency=120000'
```

ChronoIris365のSRT送信クライアントも，映像形式が受信側FFmpegに対応していれば利用できます．音声は無視します．RTSP/RTPを使う場合は `.env` の `CAPTURE_SOURCES` を編集し，必要に応じてComposeのポートを追加します．例：

```dotenv
CAPTURE_SOURCES='{"camera":"srt://0.0.0.0:9001?mode=listener&latency=120000","ipcam":"rtsp://192.168.1.20/live","rtp":"rtp://0.0.0.0:5004"}'
```

RTPはMPEG-TS等のFFmpegが直接認識できる形式を想定します．動的ペイロードのH.264/RTPなどSDPが必要な入力は未対応です．設定したURLは外部APIに公開しません．任意のURLをAPIから受け取らないため，入力先を運用者が管理できます．

## REST API

APIキーは `Authorization: Bearer ...` ヘッダーで送ります．`POST /v1/motions/captures` はセッションを開始し，IDを返します（202）．

```sh
ID=$(curl -fsS -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"source":"camera","fps":30,"chunk_duration":0.5,"root_motion":false,"record":true,"max_duration":300}' \
  "$BASE/v1/motions/captures" | python3 -c 'import json,sys;print(json.load(sys.stdin)["id"])')
# 別ターミナルで送信を開始し，このターミナルでストリームを読む
curl -fsSN -H "Authorization: Bearer $KEY" "$BASE/v1/motions/captures/$ID/stream"
# 別ターミナルで停止し，finishedになるのを確認後にダウンロード
curl -fsS -X POST -H "Authorization: Bearer $KEY" "$BASE/v1/motions/captures/$ID/stop"
curl -fsS -H "Authorization: Bearer $KEY" "$BASE/v1/motions/captures/$ID"
curl -fsS -H "Authorization: Bearer $KEY" "$BASE/v1/motions/captures/$ID/file" -o capture.vrma
```

SSEはmeta → chunk（複数）→ final → done → `[DONE]`．chunkには `start`，`end`，`vrma_base64` が含まれます．`gap` は遅いクライアントのために配信バッファ（12イベント）から古いイベントが失われたことを表します．`error` は異常終了です．生成側の既存VRM-Motion-API chunk（関節トラックJSON）とは形式が異なります．

| Method | Path | 内容 |
|---|---|---|
| GET | `/livez` | 生存確認（認証なし） |
| GET | `/v1/motions/captures/health` | モデルの準備状況とソース名 |
| POST | `/v1/motions/captures` | キャプチャ開始 |
| GET | `/v1/motions/captures/current` | 現在または直近のセッション（なければnull） |
| WS | `/v1/motions/captures/{id}/camera` | ブラウザカメラJPEG入力 |
| GET | `/v1/motions/captures/{id}` | 状態 |
| GET | `/v1/motions/captures/{id}/stream` | SSE（VRMAチャンク） |
| GET | `/v1/motions/captures/{id}/pose` | 最新の70関節・骨格回転・腰位置 |
| GET | `/v1/motions/captures/{id}/preview` | 最新JPEG（preview=trueで開始時のみ） |
| POST | `/v1/motions/captures/{id}/stop` | 停止 |
| GET | `/v1/motions/captures/{id}/file` | 録画VRMA |

CameraをAPIから利用するには `source: "browser-camera"` を指定して開始し，返却IDのWebSocketに接続します．最初のテキストメッセージは `{"api_key":"..."}`，サーバの `{"type":"ready"}` を受信後，JPEGバイナリを1枚ずつ送信し，`{"type":"ack"}` を待ちます．同一セッションに送信者は1人までです．`/health` の `source_options` に表示名と種類が追加されています．従来の `sources` とSRTのソースIDは維持しています．

`record=false,max_duration=0` で終了指示まで連続動作します．初期モデルの推論は別スレッドで開始されます．1ワーカーで起動してください．

## VRM-Motion-API統合

既存リポジトリは変更しません．2通りの接続案を同梱しました．

1. `integration/Caddyfile.example`：既存のCaddyサイトにパス単位の中継を追加します．同じAPIキーを使う場合は，video-to-vrmaのCAPTURE_API_KEYをVRM-Motion-APIのMOTION_API_KEYと一致させます．既存サイトのTLS設定と認証は維持してください．`/capture-ui` も同じホストで利用できます．
2. `integration/capture_router.py`：既存のFastAPIアプリで認証依存を渡し，`app.include_router(make_capture_router(existing_auth_dependency))` を追加します．`VIDEO_TO_VRMA_URL` と `VIDEO_TO_VRMA_API_KEY` はAPIコンテナから到達できるアドレスとバックエンド用キーを指定します．実際のアプリへの組み込みは別途必要です．ルータはキャプチャREST/SSEのみで，WebUI，モデル一覧，MCPへの登録およびCamera用WebSocket中継は行いません．Cameraも統合する場合はCaddyのWebSocket対応リバースプロキシを使用するか，別途中継処理を実装してください．

既存のVRM-Motion-API `/v1/motions/realtime` は認識用なので変更しません．FusionVRMのキャプチャSSE購読は未実装です．生成済みVRMAはファイル読み込みで試せます．

## テスト

GPUなしでの単体テスト：

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest httpx
make test
```

## 現在の制約

- MHR70の関節座標から幾何学的に骨格を復元する初期版です．MHRの生の回転パラメータは直接使用しません．肩・手首・指・足のねじれや推定が不安定な姿勢は実映像で要調整．
- 足の厳密な接地IK，足滑り抑制，顔表情，高精度の全身移動復元，複数人物の同時出力や厳密なID追跡は未実装．腰高さの初期値は標準骨格の固定値なので，座った状態で開始した場合は補正が必要です．
- SRTのローカルループバックは確認済みです（`PYTHONPATH=. python tools/srt-smoke.py`）．RTP/RTSPや遠隔ネットワークでの受信，GPU推論，Dockerビルド，VRM実表示，VRMA公式validatorでの検証は未実施．単体テストは合成データによる構造・数値検証です．
- 30 FPS，VRAM 4GB以下は目標値であって実測ではありません．推論基盤は公式PosePipelineを利用するため，内部のメッシュ計算も実行されます．
- ソースの upstream ref は `main` が初期値．ビルド成功後は `INSTANTHMR_REF` を実際に確認したコミットに固定してください．npm/pipの依存も固定化は未実施．
- モデルの利用条件は独自コードのMITとは異なります．`THIRD_PARTY.md` を参照してください．

## v0.1.1: 奥行きによる人物選択

InstantHMR の `cam_trans[2]`（カメラ座標系の推定Z，m）を使用します．Depth Anything等の追加モデルは不要です．通常は選択中の1人のみを推定し，0.5秒ごとに検出候補全員を比較します．初回は有効な正のZが最小の人物を選択します．人物矩形のIoUで追跡し，別候補が0.2mを超えて近い状態が1秒続いた場合に切り替えます．対象が見つからなければ1秒待って再選択します．対象不在時は既存仕様どおり直前姿勢を保持します．人物切替時はリターゲットの原点と平滑化をリセットし，SSE `person_switched` を通知します．切替箇所は不連続になり得ます．

|環境変数|初期値|内容|
|---|---:|---|
|CAPTURE_MAX_PERSONS|4|検出候補上限|
|CAPTURE_DEPTH_INTERVAL|0.5|比較間隔（秒）|
|CAPTURE_SWITCH_DELAY|1.0|切替条件継続時間（秒）|
|CAPTURE_DEPTH_MARGIN|0.2|切替に必要な推定Z差（m）|
|CAPTURE_LOST_TIMEOUT|1.0|消失後再選択までの秒数|

既存の .env に項目を追加しなくても初期値が適用されます．`/pose` と状態APIに `person_depth_m`，`candidates`，`person_switches` を追加しました．WebUIにも表示します．単眼推定のため絶対距離や人物の同一性は保証されません．交差・遮蔽で別人に追跡が移る可能性があります．GPU実機での速度・VRAM・切替品質は未検証です．

## v0.1.2: 標準アバターMilo

WebUIを開くとVRM-Motion-APIのMiloを自動表示します．任意のVRMを選択でき，「Miloに戻す」で標準アバターに戻せます．姿勢の最新値はアバターを変更しても引き継ぎます．

配布ZIPにMiloのバイナリは含まれていません．Dockerビルド時に既存の `takago/VRM-Motion-API` リポジトリの `motion_api/ui/milo.vrm` を取得します．`MILO_REF` で取得元のブランチ，タグ，コミットを指定できます（既定: main）．確認後はコミットに固定してください．

手元にVRM-Motion-APIがある場合は，ビルド前に次のコマンドで元のファイルをコピーできます．この場合，Miloのネットワーク取得は行いません．

```sh
python3 tools/fetch-milo.py --source ~/VRM-Motion-API/motion_api/ui/milo.vrm
make up
```

パスは実際の配置に合わせてください．取得時にGLBヘッダとVRM拡張，外部リソース参照の有無を検査します．これは完全なVRM仕様検証ではありません．オリジナルMiloのバイナリ取得，Docker実ビルド，ブラウザでの表示は開発環境では未検証です．

## v0.1.3: Camera入力と受信安定化

- Camera / SRT-stream / RTSP-stream / RTP-stream の表示名を分離．
- ブラウザのカメラ選択とJPEG/WebSocket入力（APIキー認証，単一送信者，ACKによる流量制御）．
- `/current` による既存セッション復旧と409時の再接続．
- SRT/RTP等の初回受信待ちでは無映像タイムアウトでFFmpegを再起動しない．RTSPは接続停止に備え初回から10秒タイムアウトを維持．FFmpegエラー出力をコンテナログに表示．
- `.env` の既存設定とMiloを維持．
- GPUなしのテストでは模擬姿勢モデルを利用してJPEG受信からVRMA生成まで検証．実ブラウザのカメラ・GPU・Docker再ビルドは未検証．

### v0.1.2からの更新

既存のディレクトリとは別にZIPを展開し，旧版の `.env` をコピーしてから `make up` してください．同じComposeプロジェクト名（既定はディレクトリ名 `video-to-vrma`）で起動すると既存のモデルキャッシュを再利用します．別のプロジェクト名で起動している場合はその名前を指定してください．旧版を停止する際は `make down` を使い，`docker compose down -v` は実行しないでください．

GPU不要の受信テスト：

```sh
PYTHONPATH=. python tools/srt-smoke.py
PYTHONPATH=. python tools/srt-delayed-smoke.py
python -m pytest -q
```

## v0.2.0 — 共通開始姿勢

キャプチャ開始要求の `initialPose`（任意，VRM基準の rotations/hipsOffset）から最初の映像推定姿勢へ0.35秒で遷移します．録画とライブ出力の両方に反映します．upperChestを追加して標準22ボーン＋手指の出力にしました．未指定時は従来の推定方式です．
