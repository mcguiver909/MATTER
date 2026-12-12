# EXECUTION_PROGRESS — MATTER pilot (Claude Code 작업 기록)

형식: `YYYY-MM-DD HH:MM KST · T-ID · 상태 · 사실 한 줄 · 명령 · 결과 경로`. 추측은 "미확인".

## 현재 상태 (인수인계 시점 2026-12-12 04:xx KST)
- 기준 커밋: "pilot: audit fixes I-01..I-23, tau inner-OOF, paired bootstrap, 60_hand_probe, handoff" (사용자가 push)
- 완료: 검수 수정(§CODE_FIX_LOG), audit 테스트 32 passed/1 xfailed, 합성 데이터 61→67 전체 경로 실행 확인
- 전체 `tests/` suite 187 passed (6:40). 미확인: 서버 HEAD, `work_v1b/pilot/`의 60편 산출물 존재 여부
- 다음: T01 → T02 → T03 (서버) …

## 현재 상태 (2026-12-12 11:50 KST, 압축 후 재정렬)
| T | 상태 | 결과 |
|---|---|---|
| T01 | done (63·66·67은 코드와 테스트까지, 실제 데이터 실행은 T18·H3에서) | CODE_FIX_LOG |
| T02 | 수정 전 기준 214 passed / 1 xfailed. 수정 후 전체 suite는 아래 로그 | tests/ |
| T03 | done | work_v1b/pilot_smoke_1212/ |
| T04 | done (6단계는 64 candidates 실행 후 채워짐) | work_v1b/pilot/audit_dev.md |
| T05 | done | work_v1b/pilot/candidates_dev.pkl, steps_dev.npz, timing_dev.json, audit_smoke_full.md |
| T06 | done (60건, 사람 주석 H1 대기) | work_v1b/pilot/gt_miss/ |
| T07 | done | BLOCKERS_AND_DECISIONS.md |
| T08 | done | matter/context.py |
| T09 | done | work_v1b/pilot/oracle_dev.pkl, oracle_matched_dev.pkl |
| T10 | done | work_v1b/pilot/oracle/checks.md, oracle_matched/checks.md |
| T11, T12, T14 | 다음 작업 (64·65 지원 코드 있음, 전체 dev 실행 전) | |
| T13 | todo (72 작성됨, 미실행) | |
| T15 | todo (69b 작성됨, 미실행. 전체 추출은 H2 뒤) | |
| T16 | T15 전체 추출 대기 | |
| T17 | (a) 하지 않음 | |
| T18, T19 | todo | |
| T20–T23 | 조건부·사람 대기 | |

이어서 할 명령: `64 --table oracle|oracle_matched|candidates --split dev --folds 5 --boot 300` → `65` 같은 표.

## 로그
- 2026-12-12 04:00 · T00 · done · 인수인계 문서·진행 파일 생성 · — · docs/
(아래 줄은 11:50에 소급 기록. 시각은 커밋·출력 파일의 mtime 기준이고, 모르는 것은 시각 없이 적음.)
- 2026-12-12 · T02 · done · 수정 전 코드 전체 suite 214 passed, 1 xfailed, 실패 0 (536 s). 인수인계 문서의 187과 수가 다름(이유 미확인) · `pytest -q tests` · —
- 2026-12-12 · T01/T04/T08 · done · 커밋 08e7586 (브랜치 pilot-exec-1212) · — · matter/, scripts/
- 2026-12-12 · T08 · done · 리팩터링 전후 동등성: 실제 60편 312행에서 FEATURES 최대 차이 0.0, 라벨·메타 동일 · — · pilot_bak_1212과 비교
- 2026-12-12 · T03 · done · 61/62 같은 60편(raw 없음 1), 생성기 5종, 64 roundtrip 전부 ok, 65는 INSUFFICIENT SAMPLE(양성 5) · 60→61→62→audit_smoke→64→65 `--limit 60` · work_v1b/pilot_smoke_1212/
- 2026-12-12 · T07 · done · 손 마스크 해상도는 물체와 같음. 60편 중 손 트랙이 있는 영상은 22편 · `60 --limit 60` · BLOCKERS_AND_DECISIONS.md
- 2026-12-12 11:27 · T05 · done · dev 2,541편(raw 없음 33, 실패 0), 후보 18,820, violation 277 / normal 14,034 / unknown 4,509, 229 s · `62 --split dev --workers 14` · work_v1b/pilot/candidates_dev.pkl
- 2026-12-12 11:33 · T09 · done · 위반 734행(기준 프레임 없음 26, 사용 708, 381 scenes), cn_hard 2,056, cn_easy 1,696, p_weak 518 · `70 --split dev --workers` · work_v1b/pilot/oracle_dev.pkl
- 2026-12-12 11:33 · T10 · done · transition_within_0_5s 단독 AUROC vs cn_hard 0.087(뒤집으면 0.913) → shortcut 위험 · `71 --table oracle` · work_v1b/pilot/oracle/checks.md
- 2026-12-12 11:35 · T09/T10 · done · 통제 표 2,318행: 위반 734(사용 708), cn_hard 347, cn_easy 719, p_weak 518, 115 s · `70 --matched --workers 14`, `71 --table oracle_matched` · work_v1b/pilot/oracle_matched_dev.pkl, oracle_matched/checks.md
- 2026-12-12 11:38 · T04 · done · 사건 1,426 → 프롬프트 853 → judged 트랙 741 → ±0.5 s 변화 276 → 후보 277. 4단계 우연 수준은 741건 중 28.9%, 관측 37.2% · `61 --split dev --workers 14` · work_v1b/pilot/audit_dev.md
- 2026-12-12 11:40 · T05 · done · 점검 A–G 재실행: NaN·Inf 0, 재확인 키 불일치 0/1,371 · `audit_smoke_checks.py --max-videos 200` · work_v1b/pilot/audit_smoke_full.md
- 2026-12-12 11:53 · T02 · done · 수정 후 전체 suite 227 passed, 1 xfailed, 실패 0 (580 s) · `pytest -q -p no:cacheprovider tests` · 층화(T09b) 코드 이전 상태
- 2026-12-12 11:47 · T06 · done · 카드 60장(실패 0), 원본·마스크 프레임 두 줄, 검토 시트 A 60행·B 12행. 대상은 "트랙은 있으나 변화 없음" 465건 중 seed 0 무작위 · `68 --split dev --max 60 --workers 8` · work_v1b/pilot/gt_miss/
- 2026-12-12 11:55 · T09/T10 · done · 층화: cn_change 1,752행 추가(기존 행은 동일함을 확인), 층 안 전이 AUROC 0.500 · `70`, `70 --matched`, `71` · oracle{,_matched}_dev.pkl, {oracle,oracle_matched}/checks.md, 이전 본은 work_v1b/pilot/before_strata_1212/
- 2026-12-12 12:08 · T02 · done · 층화 코드 포함 전체 suite 229 passed, 1 xfailed, 실패 0 (678 s)
- 2026-12-12 12:03 · T11/T12/T14 · running · oracle_matched 완료(E005), 사후 점검 E006 완료. oracle·candidates는 실행 중 · `64 --table ... --folds 5 --boot 300`, `65` · work_v1b/pilot/<table>/results/
- push 대기: GitHub 인증 실패
