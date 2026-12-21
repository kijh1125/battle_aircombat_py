cd C:\Users\USER
if (Test-Path battle_aircombat_edit) { Remove-Item -Recurse -Force battle_aircombat_edit }
git clone https://github.com/kijh1125/battle_aircombat_py.git battle_aircombat_edit
cd battle_aircombat_edit

$utf8 = New-Object System.Text.UTF8Encoding $false
$raw = [System.IO.File]::ReadAllText("$PWD\README.md", $utf8)
$urls = @([regex]::Matches($raw, 'https://(?:github\.com/user-attachments/assets/|user-images\.githubusercontent\.com/)[a-zA-Z0-9\-_/.]+') | ForEach-Object { $_.Value })

if ($urls.Count -lt 2) {
    Write-Host "영상 URL 2개를 찾지 못했습니다. (감지된 개수: $($urls.Count))" -ForegroundColor Red
} else {
    $readme = @'
# WVR Air Combat RL Agent (`my_ace`)

| 2D Simulation (`match.py --watch`) | 3D Replay (Tacview) |
| :---: | :---: |
| <img src="__URL_2D__" height="240" /> | <img src="__URL_3D__" height="240" /> |

JSBSim 기반 WVR(Within Visual Range) 공중전 강화학습 시뮬레이션 환경(`aircombat-rl`)에서 개발한 **Adaptive-MoE 하이브리드 전투기 에이전트** 프로젝트입니다.

> 본 저장소는 강의 제공 기반 환경(`aircombat-rl`) 위에서 직접 설계·구현한 최종 에이전트(`my_ace`)와 학습·검증 파이프라인을 정리한 포트폴리오용 레포지토리입니다.

## My Implementation (주요 구현 파일)

- `templates/project_wvr/players/my_ace/policy.py` : Adaptive-MoE (`[256, 256]`) 기반 최종 정책 추론 로직
- `templates/project_wvr/players/my_ace/wrappers.py` : 관측·행동 래퍼 및 비행 안정화 방어 로직 (`Anti-inversion`, `Spiral-arrest shield`)
- `templates/project_wvr/league_train.py` / `auto_evolve.py` : 리그 기반 자가 대결 및 진화형 학습 파이프라인
- `templates/project_wvr/distill_dreamteam.py` / `distill_v9_gen2.py` : 정책 증류(Distillation) 스크립트
- `templates/project_wvr/eval_virtual_16.py` / `stress_test_240.py` : 다중 상대 및 대규모 시드 스트레스 테스트 스크립트

## Key Engineering Highlights

1. **Adaptive-MoE 하이브리드 정책 구조**
   - `[256, 256]` 규모의 네트워크를 기반으로 교전 국면에 따라 전문화된 정책을 조합하도록 설계.
2. **비정상 기동 방어 로직 (Zero-DQ Safety Shield)**
   - 급격한 기동 중 발생하는 배면 비행 및 나선형 추락으로 인한 실격(DQ)을 방지하기 위해 `Anti-inversion` 및 `Spiral-arrest` 방어 래퍼를 설계·적용.
   - 전체 대규모 검증 시드에서 **DQ 0건** 달성.
3. **대규모 시드 기반 정량 검증**
   - 단일 상대 과적합을 막기 위해 Virtual-16 평가와 고정 시드 240경기 스트레스 테스트로 일반화 성능을 검증.

## Quantitative Evaluation Results (Final `my_ace` / v10.2)

| 평가 항목 | 경기 수 | 전적 (W - L - M - T) | 실격 (DQ) |
| :--- | :---: | :---: | :---: |
| `circler` 검증 | 40 | **40W - 0L** | **0** |
| Virtual-16 평가 | 100 | **61W - 4L - 34M - 1T** | **0** |
| 240-Game Stress Test (Seed `770000`) | 240 | **181W - 1L - 54M - 4T** | **0** |
| 240-Game Stress Test (Seed `650000`) | 240 | **190W - 4L - 42M - 4T** | **0** |
'@
    $readme = $readme.Replace('__URL_2D__', $urls[0]).Replace('__URL_3D__', $urls[1])
    [System.IO.File]::WriteAllText("$PWD\README.md", $readme, $utf8)
    git add README.md
    git commit -m "Fix README simulation GIF tags and match heights"
    git push
}
cd C:\Users\USER
Remove-Item -Recurse -Force battle_aircombat_edit
