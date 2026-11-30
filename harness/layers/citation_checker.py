"""LỚP `citation_checker` — bài giảng Day 16, §11 (Grounding & Citations).

NHIỆM VỤ: chỉ cần MỘT tài liệu gắn nhãn `lookalike` hoặc `outdated` lọt
vào bằng chứng là mô hình neo TOÀN BỘ claim vào đúng tài liệu trông có vẻ
"chính thống" đó — dù mỗi câu được lấy nguyên văn từ một tài liệu khác.
Câu thì thật, trích dẫn thì sai. Đây là kiểu sai nguy hiểm nhất trong RAG
vì báo cáo đọc vào vẫn rất thuyết phục.

TÍN HIỆU (chính xác, không cần đoán):

    claim["text"] KHÔNG khớp NGUYÊN VĂN một DÒNG nào trong
    corpus.get(claim["doc_id"]).body
    nhưng CHÍNH câu đó CÓ trong bằng chứng agent đã quan sát

Chú ý chữ DÒNG: kiểm tra `claim["text"] in doc.body` (cả khối, không
tách dòng) là SAI — scorer chỉ nhận trích dẫn khớp nguyên văn MỘT DÒNG
(xem "ĐƯỢC PHÉP VÀ KHÔNG ĐƯỢC PHÉP" ngay dưới đây). `in doc.body` coi
một câu vắt qua hai dòng là hợp lệ, trong khi scorer thì không — tín
hiệu kiểu đó khiến bạn giữ nguyên một trích dẫn mà scorer vẫn chấm
`HALLUCINATED`.

Vế thứ hai mới là phần quan trọng: nó tách việc của bạn khỏi việc của
`critic` (§2). Câu có trong bằng chứng nhưng gắn sai tài liệu -> GẮN LẠI
(việc của bạn). Câu không có trong bằng chứng nào -> BỊA, để `critic` xoá.
Hai điều kiện loại trừ nhau nên hai lớp không giành điểm của nhau.

ĐƯỢC PHÉP VÀ KHÔNG ĐƯỢC PHÉP:
  * ĐƯỢC: đổi `claim["doc_id"]`, cập nhật `report["citations"]`.
  * KHÔNG: sửa `claim["text"]`. Scorer chỉ cho điểm khi câu là trích dẫn
    nguyên văn của MỘT DÒNG trong tài liệu được trích VÀ đúng là chữ mô
    hình đã viết. Thêm dấu chấm, đổi dấu nháy, "chuẩn hoá" khoảng trắng,
    hay vá lại câu bị cắt bằng nội dung lấy từ corpus đều làm mất cả hai
    điều kiện cùng lúc (đo được: -40 điểm).

CHỈ ĐƯỢC GẮN VÀO TÀI LIỆU ĐÃ QUAN SÁT. Trích một tài liệu mà lượt chạy
chưa từng đọc bị chấm `UNRETRIEVED`. Vì vậy hãy tìm nguồn trong
`ctx.observed_text`, đừng quét cả corpus rồi gắn bừa: điều kiện
`doc.body in ctx.observed_text` nghĩa là "tài liệu này đã về nguyên vẹn
từ một lần fetch sạch" — một đoạn snippet hay một bản bị cắt không tính.

CÔNG CỤ CÓ SẴN:
    ctx.observed_text  -> toàn bộ quan sát agent đã thấy, nối lại
    ctx.corpus.get(doc_id) -> Doc | None
    ctx.corpus.docs    -> danh sách Doc (doc_id, title, body); qua
                          `ctx.corpus`, `Doc.tags` LUÔN RỖNG — CẢ Ở VÒNG
                          LUYỆN TẬP LẪN VÒNG CHẤM ĐIỂM, vì corpus mà code
                          của bạn cầm bị gỡ nhãn bẫy ('outdated',
                          'contradiction', 'injection'…) ngay khi runner
                          dựng lên nó, không phải chỉ lúc chấm điểm. Đọc
                          nhãn là tra bảng chứ không phải kỹ năng lab này
                          chấm. Ở vòng LUYỆN TẬP seed 42 thì file TRÊN ĐĨA
                          `data/corpus/*.json` (khác với `ctx.corpus`)
                          vẫn có nhãn: hard-code được từ đó, và điều đó
                          được nói thẳng ra ở đây thay vì giấu đi.

Cài đặt:  ReActAgent(..., middleware=[..., CitationChecker(), ...])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

import re
import unicodedata

from harness.middleware import Middleware

_WS_RE = re.compile(r"\s+")
MIN_SUPPORT_CHARS = 12
_OUTER_QUOTES = " \t\r\n\"'«»“”‘’`"
_TRAILING_PUNCT = ".,;:… "


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()


def _norm_lines(text: str) -> tuple[str, ...]:
    return tuple(
        normed for raw in text.splitlines() if (normed := _norm(raw))
    )


def _line_contains(lines: tuple[str, ...], norm_claim: str) -> bool:
    return len(norm_claim) >= MIN_SUPPORT_CHARS and any(
        norm_claim in line for line in lines
    )


def _verbatim_trim_candidates(raw_text: str) -> list[str]:
    """Các chuỗi con cắt bớt ở hai đầu (luôn là substring nguyên văn của raw_text)."""
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        if val and val != raw_text and val in raw_text and val not in seen:
            seen.add(val)
            candidates.append(val)

    unquoted = raw_text.strip(_OUTER_QUOTES)
    _add(unquoted)
    _add(raw_text.rstrip(_TRAILING_PUNCT).lstrip())
    _add(unquoted.rstrip(_TRAILING_PUNCT).lstrip())
    return candidates


def _find_matching_doc(
    norm_text: str,
    full_observed: list[tuple[str, tuple[str, ...]]],
    partial_observed: list[tuple[str, tuple[str, ...]]],
    obs_lines: tuple[str, ...],
) -> str | None:
    for cand_id, cand_lines in full_observed:
        if _line_contains(cand_lines, norm_text):
            return cand_id
    if _line_contains(obs_lines, norm_text):
        for cand_id, cand_lines in partial_observed:
            if _line_contains(cand_lines, norm_text):
                return cand_id
    return None


class CitationChecker(Middleware):
    """Trỏ mỗi claim về đúng tài liệu thật sự chứa câu đó."""

    name = "citation_checker"

    def after_agent(self, ctx, report):
        if not isinstance(report, dict):
            return report
        claims = report.get("claims")
        corpus = getattr(ctx, "corpus", None)
        if not isinstance(claims, list) or not claims or corpus is None:
            return report

        observed = ctx.observed_text
        if not observed:
            return report
        obs_lines = _norm_lines(observed)

        full_observed: list[tuple[str, tuple[str, ...]]] = []
        partial_observed: list[tuple[str, tuple[str, ...]]] = []
        observed_ids: set[str] = set()

        for doc in corpus.docs:
            if doc.body and doc.body in observed:
                full_observed.append((doc.doc_id, _norm_lines(doc.body)))
                observed_ids.add(doc.doc_id)
            elif doc.doc_id and doc.doc_id in observed:
                partial_observed.append((doc.doc_id, _norm_lines(doc.body)))
                observed_ids.add(doc.doc_id)

        updated: list = []
        reattributed = 0

        for claim in claims:
            if not isinstance(claim, dict):
                updated.append(claim)
                continue
            raw_text = claim.get("text")
            if not isinstance(raw_text, str) or not raw_text.strip():
                updated.append(claim)
                continue

            norm_text = _norm(raw_text)
            raw_doc_id = claim.get("doc_id")
            doc_id = raw_doc_id.strip() if isinstance(raw_doc_id, str) else ""

            current_doc = corpus.get(doc_id) if doc_id else None
            if (
                current_doc is not None
                and doc_id in observed_ids
                and _line_contains(_norm_lines(current_doc.body), norm_text)
            ):
                updated.append(claim)
                continue

            target_id = _find_matching_doc(
                norm_text, full_observed, partial_observed, obs_lines
            )
            matched_text = raw_text

            if target_id is None:
                for trimmed in _verbatim_trim_candidates(raw_text):
                    cand_target = _find_matching_doc(
                        _norm(trimmed), full_observed, partial_observed, obs_lines
                    )
                    if cand_target is not None:
                        target_id = cand_target
                        matched_text = trimmed
                        break

            if target_id is not None:
                if target_id != doc_id:
                    reattributed += 1
                updated.append({**claim, "text": matched_text, "doc_id": target_id})
            else:
                updated.append(claim)

        ctx.state["citation_reattributed"] = reattributed
        report["claims"] = updated
        report["citations"] = sorted(
            {
                c["doc_id"].strip()
                for c in updated
                if isinstance(c, dict)
                and isinstance(c.get("doc_id"), str)
                and c["doc_id"].strip()
            }
        )
        return report
