"""Build a Vietnamese PDF from measured Stage 3 artifacts; never infer missing scores.

Use the bundled document Python runtime (reportlab, pdfplumber).
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import os
from pathlib import Path
import random
import statistics
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.graphics.shapes import Drawing, Rect, String

from common import ROOT, RUN, PDF_PATH

OUTPUT = PDF_PATH
LABELS = {"closed_book": "Closed-book", "bge_m3": "RAG BGE-M3", "arctic": "RAG Arctic-Embed"}
PREFIX = {"closed_book": "Zero_Shot", "bge_m3": "Retrieved_RAG", "arctic": "Retrieved_RAG"}
NAVY = colors.HexColor("#143047")
TEAL = colors.HexColor("#087E8B")
ORANGE = colors.HexColor("#C56D20")
GREY = colors.HexColor("#536575")
LIGHT = colors.HexColor("#EAF1F5")
NOW = dt.datetime.now(dt.timezone(dt.timedelta(hours=7)))


def read_json(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else ({} if default is None else default)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def checkpoints():
    result = {}
    for name in LABELS:
        rows = {}
        path = RUN / name / "predictions.jsonl"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                    rows[int(r["sample_index"])] = r
                except (ValueError, KeyError):
                    pass  # A live job may be writing the last line.
        result[name] = rows
    return result


def measured_scores():
    full = RUN / "evaluation/full"
    pilot = RUN / "evaluation/pilot_5"
    eval_root = full if (RUN / "evaluation_full_complete.json").exists() else pilot
    score_maps = {}
    for name in LABELS:
        records = {}
        for path in sorted((eval_root / name).glob("chunk_*/answer_correctness_by_sample.csv")):
            for r in read_csv(path):
                try:
                    value = float(r[PREFIX[name] + "_Answer_Correctness"])
                    if math.isfinite(value):
                        records[int(r["sample_index"])] = r
                except (ValueError, KeyError):
                    pass
        score_maps[name] = records
    common = sorted(set.intersection(*(set(m) for m in score_maps.values())))
    stats = []
    for name in LABELS:
        values = [float(score_maps[name][i][PREFIX[name] + "_Answer_Correctness"]) for i in common]
        f1 = [float(score_maps[name][i][PREFIX[name] + "_Token_F1"]) for i in common]
        em = [float(score_maps[name][i][PREFIX[name] + "_Exact_Match_Norm"]) for i in common]
        stats.append({"configuration": name, "n_common": len(common),
                      "answer_correctness": statistics.mean(values) if values else None,
                      "token_f1": statistics.mean(f1) if f1 else None,
                      "exact_match": statistics.mean(em) if em else None})
    deltas = []
    if common:
        for a, b in [("bge_m3", "closed_book"), ("arctic", "closed_book"), ("bge_m3", "arctic")]:
            diffs = [float(score_maps[a][i][PREFIX[a] + "_Answer_Correctness"])
                     - float(score_maps[b][i][PREFIX[b] + "_Answer_Correctness"]) for i in common]
            rng = random.Random(42)
            boot = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(2000))
            deltas.append({"comparison": f"{a}_minus_{b}", "mean_delta": statistics.mean(diffs),
                           "bootstrap_95_ci": [boot[49], boot[1949]],
                           "improved": sum(v > 1e-9 for v in diffs),
                           "worsened": sum(v < -1e-9 for v in diffs),
                           "tied": sum(abs(v) <= 1e-9 for v in diffs)})
    return eval_root, score_maps, common, stats, deltas


def main():
    candidates = [(os.getenv("STAGE3_FONT_REGULAR", ""), os.getenv("STAGE3_FONT_BOLD", "")),
                  ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
                  ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")]
    fonts = next(((a, b) for a, b in candidates if a and b and Path(a).is_file() and Path(b).is_file()), None)
    if fonts is None:
        raise FileNotFoundError("Set STAGE3_FONT_REGULAR and STAGE3_FONT_BOLD to Unicode TrueType fonts")
    pdfmetrics.registerFont(TTFont("Arial", fonts[0]))
    pdfmetrics.registerFont(TTFont("Arial-Bold", fonts[1]))
    pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold", italic="Arial", boldItalic="Arial-Bold")
    styles = {
        "body": ParagraphStyle("BodyVN", fontName="Arial", fontSize=9.4, leading=14, textColor=NAVY, spaceAfter=7),
        "small": ParagraphStyle("SmallVN", fontName="Arial", fontSize=8, leading=11.5, textColor=GREY, spaceAfter=6),
        "h1": ParagraphStyle("H1VN", fontName="Arial-Bold", fontSize=21, leading=27, textColor=NAVY, spaceAfter=13),
        "h2": ParagraphStyle("H2VN", fontName="Arial-Bold", fontSize=12.5, leading=17, textColor=TEAL, spaceBefore=9, spaceAfter=8),
        "title": ParagraphStyle("TitleVN", fontName="Arial-Bold", fontSize=29, leading=36, textColor=NAVY, spaceAfter=16),
        "cell": ParagraphStyle("CellVN", fontName="Arial", fontSize=8.1, leading=11, textColor=NAVY),
        "th": ParagraphStyle("TableHeadVN", fontName="Arial-Bold", fontSize=8.1, leading=11, textColor=colors.white),
    }

    def p(text, style="body"):
        return Paragraph(text, styles[style])

    def table(headers, rows, widths):
        content = [[p(escape(str(v)), "th") for v in headers]]
        content += [[p(escape(str(v)), "cell") for v in row] for row in rows]
        t = Table(content, colWidths=widths, hAlign="LEFT", repeatRows=1)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
            ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LINEBELOW", (0, 0), (-1, 0), 0.7, NAVY),
        ]))
        return t

    def bar_chart(items, title):
        d = Drawing(500, 155)
        d.add(String(0, 141, title, fontName="Arial-Bold", fontSize=10.5, fillColor=NAVY))
        for j, (name, value, color) in enumerate(items):
            y = 106 - j * 33
            d.add(String(0, y + 4, name, fontName="Arial", fontSize=9, fillColor=NAVY))
            d.add(Rect(140, y, 305, 16, fillColor=LIGHT, strokeColor=None))
            d.add(Rect(140, y, 305 * value, 16, fillColor=color, strokeColor=None))
            d.add(String(454, y + 3, f"{value:.3f}", fontName="Arial-Bold", fontSize=9, fillColor=NAVY))
        return d

    audit = read_json(RUN / "audit.json")
    state = read_json(RUN / "status.json")
    cp = checkpoints()
    eval_root, score_maps, common, stats, deltas = measured_scores()
    n = audit.get("dataset_rows", 1129)
    scored_n = n - len(audit.get("empty_answer_indices", []))
    counts = {name: sum(r.get("status") == "ok" for r in records.values()) for name, records in cp.items()}
    full_done = (RUN / "evaluation_full_complete.json").exists() and len(common) == scored_n
    result_label = "KẾT QUẢ TOÀN BỘ" if full_done else "BÁO CÁO TIẾN ĐỘ / CHẠY THỬ"
    summary = {"generated_at": NOW.isoformat(), "full_complete": full_done, "status": state,
               "generation_counts": counts, "common_scored_ids": common, "scores": stats, "paired_deltas": deltas}
    (RUN / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    story = []
    story += [Spacer(1, 20), p("KAZAKH QUESTION ANSWERING", "h2"), p("Stage 3<br/>End-to-End Comparison", "title"),
              p(result_label, "h2"),
              p("So sánh KazLLM-8B closed-book với RAG sử dụng BGE-M3 và Arctic-Embed trên cùng bộ câu hỏi."),
              p(f"Cập nhật: {NOW.strftime('%d/%m/%Y %H:%M')} (UTC+7).", "small"), Spacer(1, 12)]
    story.append(table(["Quy mô dữ liệu", "Sinh câu trả lời", "Đã chấm chung"],
                       [[f"{n:,} câu hỏi; {scored_n:,} có đáp án chuẩn", f"{sum(counts.values()):,} / {n*3:,} lượt thành công", f"{len(common):,} câu x 3 cấu hình"]],
                       [180, 160, 171]))
    story += [Spacer(1, 15), p("Kết quả có thể kết luận", "h2")]
    if common:
        best = max(stats, key=lambda r: r["answer_correctness"])
        story.append(p(f"Trên <b>{len(common)} câu được chấm chung</b>, {LABELS[best['configuration']]} có Answer Correctness trung bình cao nhất: <b>{best['answer_correctness']:.4f}</b>."))
        for r in deltas[:2]:
            name = "BGE-M3" if r['comparison'].startswith('bge') else "Arctic-Embed"
            story.append(p(f"RAG {name} so với closed-book: chênh lệch tuyệt đối <b>{r['mean_delta']:+.4f}</b> trên thang điểm 0-1."))
    else:
        story.append(p("Chưa có đủ điểm chấm chung của ba cấu hình để kết luận mức cải thiện chất lượng câu trả lời."))
    if not full_done:
        story.append(p("<b>Đây chưa phải kết quả Stage 3 toàn bộ.</b> Điểm chạy thử trên 5 câu đầu chỉ kiểm tra pipeline; không đại diện cho toàn bộ 1.129 câu và không đủ để khẳng định retriever nào tốt hơn nói chung."))
    story.append(p(f"Trạng thái ghi nhận: {escape(state.get('phase', 'đang chuẩn bị'))}. Kết quả Stage 1 được kế thừa từ file có sẵn, không phải lượt chạy mới trong báo cáo này.", "small"))
    if state.get("error"):
        story.append(p("<b>Lỗi cần xử lý:</b> " + escape(state["error"]), "small"))

    story += [PageBreak(), p("01 / Thiết kế thí nghiệm", "h1"),
              p("Mục tiêu", "h2"),
              p("(1) Đo lợi ích RAG thực tế so với năng lực closed-book của cùng generator. (2) Kiểm tra retriever có chất lượng retrieval khác nhau có tạo ra khác biệt về độ đúng câu trả lời hay không."),
              table(["Cấu hình", "Đầu vào generator", "Đối chứng"], [
                  ["Closed-book", "Question", "Baseline dùng chung một lần"],
                  ["RAG BGE-M3", "Question + Retrieved_Context từ BGE-M3", "So với closed-book và Arctic"],
                  ["RAG Arctic-Embed", "Question + Retrieved_Context từ Arctic", "So với closed-book và BGE-M3"],
              ], [115, 245, 151]), Spacer(1, 8),
              p("Cấu hình được giữ cố định", "h2"),
              p("Generator: <b>issai/Llama-3.1-KazLLM-1.0-8B</b>. Seed 42; greedy decoding (do_sample=False); max_input_tokens=2048; max_new_tokens=64; repetition_penalty=1.05. temperature=0.2 và top_p=1.0 được lưu nhưng không áp dụng khi greedy decoding."),
              p("Retriever: dense embeddings đã chuẩn hóa L2; FAISS inner product; top-5; chỉ giữ passage có score &gt; 0.35; loại trùng Context theo nội dung. Query được encode theo batch để tăng tốc, không thay đổi công thức truy hồi."),
              p("Độ trung thực với code gốc", "h2"),
              p("Giữ nguyên prompt và hàm sinh từ Stage_2_3/stage2_3_runner.py. Prompt tiếng Kazakh là bản tái dựng trong repository hiện tại, không được xác nhận là prompt nguyên bản của tác giả. Answer chỉ dùng làm nhãn chấm; gold Context không được đưa vào prompt retrieved-RAG."),
              p("Môi trường: CPU, bfloat16; batch sinh 4; 8 luồng CPU. Bản chạy này không sử dụng CUDA hoặc lượng tử hóa 4-bit. Không dùng Ideal-RAG để thay thế kết quả Stage 3.")]

    story += [PageBreak(), p("02 / Dữ liệu và retrieval", "h1"),
              p(f"Bộ dữ liệu có {n:,} câu hỏi, {audit.get('unique_contexts', 992):,} Context duy nhất và {audit.get('duplicate_questions', 0)} câu hỏi trùng. Mẫu sample_index=840 thiếu Answer sau khi loại khoảng trắng: vẫn giữ trong dữ liệu sinh, loại khỏi phép chấm chung."),
              p("Bằng chứng chọn retriever từ Stage 1", "h2")]
    stage1 = audit.get("stage1_results", [])
    rows = []
    for r in stage1:
        short = {"BAAI/bge-m3": "BGE-M3", "snowflake/snowflake-arctic-embed-l-v2.0": "Arctic-Embed",
                 "intfloat/multilingual-e5-base": "E5-base", "sentence-transformers/LaBSE": "LaBSE"}.get(r["Model"], r["Model"])
        rows.append([short, f"{r['Recall@1']:.4f}", f"{r['Recall@5']:.4f}", f"{r['MRR']:.4f}"])
    story.append(table(["Retriever", "Recall@1", "Recall@5", "MRR"], rows, [205, 102, 102, 102]))
    story += [Spacer(1, 8), p("BGE-M3 đứng đầu các retriever dense trong kết quả có sẵn; Arctic-Embed đứng thứ hai. Vì vậy hai retriever được chọn để giữ generator cố định và thay đổi chất lượng retrieval."),
              p("Retrieval mới trên corpus cục bộ", "h2")]
    retrieval = {name: read_json(RUN / f"retrieval/{key}_summary.json") for name, key in [("BGE-M3", "bge-m3"), ("Arctic-Embed", "snowflake")]}
    rows = []
    for name, r in retrieval.items():
        rows.append([name, str(r.get("rows", "Chưa xong")), f"{r['gold_hit_top5_after_threshold']:.4f}" if r else "Chưa có", str(r.get("empty_contexts", "Chưa có"))])
    story.append(table(["Retriever", "Số câu", "Gold hit@5 sau lọc", "Context rỗng"], rows, [155, 90, 156, 110]))
    timed = [f"{name}: {r['elapsed_s']:.1f} giây" for name, r in retrieval.items() if r]
    story.append(p("Thời gian retrieval đo trong lượt này: " + "; ".join(timed) + ". BGE-M3 dùng lại cache vector tài liệu; Arctic encode mới toàn bộ tài liệu. Không dùng các thời gian này để xếp hạng tốc độ model công bằng.", "small"))
    story += [Spacer(1, 8), p("Gold hit ở đây kiểm tra đúng passage Context trong corpus cục bộ của bộ 1.129 câu. Đây không phải cùng benchmark hay cùng định nghĩa với Recall@5 Stage 1; không so sánh trực tiếp hai cột như cùng một phép đo.", "small"),
              p("Cùng threshold 0.35 không đảm bảo tỷ lệ lọc tương đương giữa hai không gian embedding. Kết quả phản ánh cả retriever và chính sách lọc context đã chọn, không cô lập riêng kiến trúc embedding.", "small"),
              p("Corpus được dựng từ Context của chính bộ QA, phù hợp phép thử truy hồi trên corpus đã biết. Kết quả không chứng minh khả năng tổng quát hóa sang một corpus bên ngoài chưa được kiểm tra.", "small")]

    story += [PageBreak(), p("03 / Chất lượng câu trả lời", "h1"),
              p(f"Phạm vi: {'toàn bộ' if full_done else 'chạy thử / tiến độ'}, {len(common)} câu có điểm hữu hạn ở cả ba cấu hình. Chỉ so sánh trên cùng các sample_index; lỗi sinh, lỗi chấm và đáp án chuẩn trống không được biến thành điểm 0."),
              p("RAGAS Answer Correctness là chỉ số chính theo evaluator hiện tại. Judge: gpt-4o-mini; embedding: text-embedding-3-small; endpoint OpenRouter theo cấu hình API đã kiểm tra. EM chuẩn hóa và Token-F1 là chỉ số phụ, không thay thế chấm ngữ nghĩa.")]
    if common:
        story.append(bar_chart([(LABELS[r["configuration"]], r["answer_correctness"], [GREY, TEAL, ORANGE][j]) for j, r in enumerate(stats)], "Answer Correctness trung bình - cùng tập mẫu"))
        story.append(table(["Cấu hình", "N chung", "Correctness", "Token-F1", "EM"],
                           [[LABELS[r['configuration']], r['n_common'], f"{r['answer_correctness']:.4f}", f"{r['token_f1']:.4f}", f"{r['exact_match']:.4f}"] for r in stats], [160, 62, 105, 92, 92]))
        story += [Spacer(1, 10), p("Chênh lệch theo từng câu", "h2")]
        names = ["BGE-M3 - closed-book", "Arctic - closed-book", "BGE-M3 - Arctic"]
        story.append(table(["So sánh", "Delta", "Tốt hơn / kém hơn / bằng"],
                           [[name, f"{r['mean_delta']:+.4f}", f"{r['improved']} / {r['worsened']} / {r['tied']}"] for name, r in zip(names, deltas)], [215, 90, 206]))
        caution = "Hai retriever chỉ cung cấp một phép đối chiếu, chưa đủ để suy ra tương quan tổng quát." if full_done else "Chạy thử 5 câu không đủ để kết luận về tương quan chất lượng retriever và generator."
        story.append(p("Delta là chênh lệch tuyệt đối trên thang 0-1, không phải phần trăm tăng tương đối. Chênh lệch nhỏ có thể chịu ảnh hưởng bởi tính ngẫu nhiên của judge. " + caution, "small"))
    else:
        story.append(p("Chưa có bảng điểm chung. Không sử dụng lại điểm chạy Stage 2.3 cũ để trình bày như kết quả Stage 3 mới."))

    story += [PageBreak(), p("04 / Minh họa theo từng câu", "h1"),
              p("Ví dụ giúp đối chiếu đáp án, đầu ra và điểm chấm; không thay thế phân tích trên toàn bộ tập dữ liệu.", "small")]
    examples = common[:2] if common else sorted(set.intersection(*(set(r) for r in cp.values())))[:2]
    if not examples:
        story.append(p("Chưa có mẫu hoàn thành đủ ba cấu hình để trình bày đối chiếu."))
    for i in examples:
        ref = cp["closed_book"][i]
        story += [p(f"Mẫu #{i}", "h2"), p("<b>Câu hỏi:</b> " + escape(ref["Question"])),
                  p("<b>Đáp án chuẩn:</b> " + escape(ref["Answer"]))]
        for name in LABELS:
            answer = cp[name].get(i, {}).get("Generated_Answer", "Chưa có")
            score = score_maps[name].get(i, {}).get(PREFIX[name] + "_Answer_Correctness")
            suffix = f" (AC={float(score):.4f})" if score else ""
            story.append(p(f"<b>{LABELS[name]}{suffix}:</b> " + escape(answer[:900]) + (" ... [rút gọn]" if len(answer) > 900 else ""), "small"))
        story.append(Spacer(1, 6))

    story += [PageBreak(), p("05 / Tiến độ và tái lập", "h1")]
    progress_rows = []
    for name, records in cp.items():
        errors = sum(r.get("status") != "ok" for r in records.values())
        reused = sum(r.get("Checkpoint_Source", "new_stage3_run") != "new_stage3_run" for r in records.values())
        clipped = sum(r.get("Prompt_Tokens_Before_Truncation", 0) > 2048 for r in records.values())
        progress_rows.append([LABELS[name], counts[name], errors, reused, clipped])
    story.append(table(["Cấu hình", "OK", "Lỗi", "Tái dùng", "Cắt prompt*"], progress_rows, [180, 65, 65, 90, 111]))
    story += [Spacer(1, 8), p("*Chỉ đếm lượt sinh mới có đo độ dài trước cắt. Với prompt dài, tokenizer cắt bên trái để giữ phần câu hỏi ở cuối; passage đúng có thể bị cắt khỏi đầu vào thực tế.", "small")]
    new_records = [r for records in cp.values() for r in records.values() if r.get('Checkpoint_Source') == 'new_stage3_run' and r.get('status') == 'ok']
    if new_records:
        avg_s = statistics.mean(float(r['Latency_ms']) / 1000 for r in new_records)
        remaining = n * 3 - sum(counts.values())
        estimate_h = remaining * avg_s / 3600
        story.append(p(f"Lượt sinh mới: {len(new_records)} đầu ra; độ trễ trung bình phân bổ theo batch {avg_s:.1f} giây/đầu ra. Với tốc độ này, phần sinh còn lại ước tính khoảng {estimate_h:.1f} giờ, chưa tính chấm API. Đây là ngoại suy từ tiến độ hiện tại, không phải cam kết thời gian hoàn tất.", "small"))
    story += [
              p("Tái sử dụng checkpoint", "h2"),
              p("Chỉ tái dùng đầu ra cũ khi Question, Answer, prompt đầy đủ, Model_ID, dtype và toàn bộ tham số decoding khớp. Nguồn checkpoint được ghi trong mỗi record. Điểm RAGAS được chấm mới cho tập so sánh hiện tại; baseline không được sinh/chấm lặp riêng cho mỗi retriever."),
              p("Các file để kiểm chứng", "h2"),
              p("Trong runs/stage3_20261208/: audit.json lưu cấu hình và SHA-256 của dữ liệu/code; retrieval/ lưu context, score và gold-hit; closed_book/, bge_m3/, arctic/ lưu checkpoint; evaluation/ lưu điểm từng câu và log API; status.json lưu tiến độ; analysis_summary.json lưu các số liệu dùng trong PDF.", "small"),
              p("Lệnh chạy tiếp toàn bộ từ repository root", "h2"),
              p(".\\.venv\\Scripts\\python.exe Code/Stage_3/run_stage3.py --batch-size 4 --threads 8 --reuse-verified --evaluate", "small"),
              p("Lệnh trên tiếp tục checkpoint, không xóa các đầu ra đã có. " + ("PDF được tạo sau khi đã chấm đủ tập mẫu hợp lệ chung." if full_done else "Chạy CPU có thể kéo dài nhiều giờ. PDF hiện tại là ảnh chụp kết quả tại thời điểm cập nhật; tiến trình stage3_job.py tự tạo lại sau khi toàn bộ quá trình chấm kết thúc.")),
              p("Giới hạn cần giữ khi diễn giải", "h2"),
              p("Lựa chọn KazLLM được giữ theo runner hiện có; chưa phải kết luận generator tốt nhất nếu chưa so sánh nhiều generator ở Stage 2. Hai retriever không đủ để suy ra quan hệ tương quan tổng quát. Chưa xác nhận prompt nguyên bản tác giả. Kết quả judge có thể thay đổi giữa các lần gọi; không khẳng định tái lập chính xác từng điểm.", "small")]

    def footer(canvas, doc):
        canvas.saveState()
        w, h = A4
        canvas.setStrokeColor(TEAL)
        canvas.setLineWidth(1)
        canvas.line(42, h - 31, w - 42, h - 31)
        canvas.setFont("Arial", 8)
        canvas.setFillColor(GREY)
        canvas.drawString(42, h - 24, "KAZAKH-QA  /  STAGE 3")
        canvas.drawString(42, 25, f"{NOW.strftime('%d/%m/%Y %H:%M')} UTC+7  |  {'Toàn bộ' if full_done else 'Tiến độ / chạy thử'}")
        canvas.drawRightString(w - 42, 25, str(doc.page))
        canvas.restoreState()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, rightMargin=42, leftMargin=42,
                            topMargin=48, bottomMargin=45, title="Báo cáo Stage 3 - Kazakh-QA",
                            author="Kazakh-QA experiment workflow")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    import pdfplumber
    with pdfplumber.open(OUTPUT) as pdf:
        text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        assert "End-to-End Comparison" in text and "Correctness" in text
        assert "\ufffd" not in text
        bad = [(i + 1, c["text"]) for i, page in enumerate(pdf.pages) for c in page.chars
               if c["x0"] < 36 or c["x1"] > page.width - 36 or c["top"] < 10 or c["bottom"] > page.height - 15]
        assert not bad, bad[:5]
        checks = {"pages": len(pdf.pages), "out_of_bounds_characters": len(bad),
                  "text_checked": True, "generated_at": NOW.isoformat()}
    (RUN / "pdf_verification.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(OUTPUT)
    print(json.dumps({"full_complete": full_done, "common_scored": len(common), "counts": counts}, ensure_ascii=False))


if __name__ == "__main__":
    main()
