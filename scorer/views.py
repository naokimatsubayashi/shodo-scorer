import json

from django import forms
from django.contrib import messages
from django.core.exceptions import ValidationError
from django.shortcuts import render, get_object_or_404, redirect
from django.http import JsonResponse, HttpResponseBadRequest
from django.urls import reverse
from django.views.decorators.http import require_GET, require_POST

from .models import Sample, Submission
from .scoring import score_overlap
from .scoring_pencil import score_pencil


# トップ画面（最初に表示される2択画面）
def top(request):
    return render(request, "scorer/top.html")


# お手本一覧（従来のhome.htmlを使う：先生/運営者向けの一覧でもOK）
def home(request):
    samples = Sample.objects.order_by("-id")
    return render(request, "scorer/home.html", {"samples": samples})


def _current_sample(request, writing_type):
    sample_id = request.session.get(f"current_sample_{writing_type}")
    return Sample.objects.filter(id=sample_id, writing_type=writing_type).first()


def _image_from_request(request):
    return forms.ImageField().clean(request.FILES.get("image"))


@require_GET
def writing_start(request, writing_type):
    if writing_type not in Sample.WritingType.values:
        return HttpResponseBadRequest("invalid writing type")

    return render(request, "scorer/writing_start.html", {
        "writing_type": writing_type,
        "writing_type_label": Sample.WritingType(writing_type).label,
        "sample": _current_sample(request, writing_type),
    })


@require_POST
def set_current_sample(request, writing_type):
    if writing_type not in Sample.WritingType.values:
        return HttpResponseBadRequest("invalid writing type")

    try:
        image = _image_from_request(request)
    except ValidationError:
        messages.error(request, "写真を読み取れませんでした。もう一度選んでください。")
        return redirect("writing_start", writing_type=writing_type)

    sample = Sample.objects.create(
        title=f"{Sample.WritingType(writing_type).label}のお手本",
        image=image,
        writing_type=writing_type,
    )
    request.session[f"current_sample_{writing_type}"] = sample.pk
    return redirect("writing_start", writing_type=writing_type)


@require_POST
def create_submission(request, writing_type):
    if writing_type not in Sample.WritingType.values:
        return HttpResponseBadRequest("invalid writing type")

    sample = _current_sample(request, writing_type)
    if sample is None or str(sample.pk) != request.POST.get("sample_id"):
        messages.error(request, "お手本を確認してから、作品を入力してください。")
        return redirect("writing_start", writing_type=writing_type)

    try:
        image = _image_from_request(request)
    except ValidationError:
        messages.error(request, "写真を読み取れませんでした。もう一度選んでください。")
        return redirect("writing_start", writing_type=writing_type)

    submission = Submission.objects.create(sample=sample, image=image)
    return redirect(f"{reverse('submit', args=[sample.pk])}?submission={submission.pk}")


# 子ども用：サムネ付きでお手本を選ぶ画面
def sample_select(request):
    writing_type = request.GET.get("mode", Sample.WritingType.BRUSH)
    if writing_type not in Sample.WritingType.values:
        return HttpResponseBadRequest("invalid writing type")

    samples = Sample.objects.filter(writing_type=writing_type).order_by("-id")
    writing_type_label = Sample.WritingType(writing_type).label
    return render(request, "scorer/sample_select.html", {
        "samples": samples,
        "writing_type": writing_type,
        "writing_type_label": writing_type_label,
    })


# 先生用：お手本登録（管理画面不要）
def sample_new(request):
    if request.method == "POST":
        title = request.POST.get("title", "").strip()
        image = request.FILES.get("image")
        writing_type = request.POST.get("writing_type", Sample.WritingType.BRUSH)

        if writing_type not in Sample.WritingType.values:
            return HttpResponseBadRequest("invalid writing type")

        if title and image:
            Sample.objects.create(
                title=title,
                image=image,
                writing_type=writing_type,
            )
            return redirect(
                f"{reverse('sample_select')}?mode={writing_type}"
            )

        return render(request, "scorer/sample_new.html", {
            "title": title,
            "writing_type": writing_type,
            "error": "タイトルと写真を入れてください。"
        })

    return render(request, "scorer/sample_new.html")


# 提出・位置合わせ画面（submit.htmlを表示）
def submit(request, sample_id: int):
    sample = get_object_or_404(Sample, id=sample_id)

    if request.method == "POST":
        img = request.FILES.get("image")
        if not img:
            return HttpResponseBadRequest("image is required")

        Submission.objects.create(sample=sample, image=img)
        return redirect("submit", sample_id=sample.id)

    submission_id = request.GET.get("submission")
    if submission_id:
        if not submission_id.isdecimal():
            return HttpResponseBadRequest("invalid submission")
        latest_submission = get_object_or_404(sample.submissions, id=submission_id)
    else:
        latest_submission = sample.submissions.order_by("-id").first()
    return render(request, "scorer/submit.html", {
        "sample": sample,
        "latest_submission": latest_submission,
        "direct_alignment": bool(submission_id),
        "writing_type_label": sample.get_writing_type_display(),
    })


# 採点API（submit.htmlのJSが叩く）
@require_POST
def score(request, submission_id: int):
    sub = get_object_or_404(Submission, id=submission_id)

    try:
        payload = json.loads(request.body.decode("utf-8"))
        tx = float(payload.get("tx", 0))
        ty = float(payload.get("ty", 0))
        scale = float(payload.get("scale", 1))
        rotate = float(payload.get("rotate", 0))
    except Exception:
        return HttpResponseBadRequest("invalid json")

    sub.tx, sub.ty, sub.scale, sub.rotate = tx, ty, scale, rotate

    scoring_function = (
        score_pencil
        if sub.sample.writing_type == Sample.WritingType.PENCIL
        else score_overlap
    )
    score_value, detail = scoring_function(
        sub.sample.image.path,
        sub.image.path,
        tx=tx,
        ty=ty,
        scale=scale,
        rotate=rotate,
    )
    sub.score = None if detail.get("line_detection_error") else score_value
    sub.detail_json = detail
    sub.save()

    return JsonResponse({
        "ok": True,
        "score": sub.score,
        "detail": detail,
        "redirect": f"/result/{sub.id}/",
    })


def _rank_from_score(score_value: float) -> str:
    if score_value >= 90:
        return "S"
    if score_value >= 80:
        return "A"
    if score_value >= 70:
        return "B"
    if score_value >= 60:
        return "C"
    return "D"


def _comment_from_detail(score_value: float, detail: dict) -> str:
    if detail.get("line_detection_error") == "sample":
        return "お手本の線を読み取れませんでした。先生にお手本の写真を確認してもらってね。"
    if detail.get("line_detection_error") == "submission":
        return "作品の線を読み取れませんでした。写真と位置を確認して、もう一度試してね。"

    if score_value >= 90:
        base = "とても上手！お手本にかなり近いです。"
    elif score_value >= 80:
        base = "よく合っています。あと少しそろえるとさらに良くなります。"
    elif score_value >= 70:
        base = "だいぶ形は合っています。ズレを少し直すと点が上がります。"
    else:
        base = "まずは大きく形を合わせるところから練習すると伸びます。"

    precision = float(detail.get("precision", 0.0) or 0.0)
    recall = float(detail.get("recall", 0.0) or 0.0)

    if precision + recall > 0:
        if precision + 0.03 < recall:
            extra = "はみ出しが少し多めです（線を枠の中におさめる意識で）。"
        elif recall + 0.03 < precision:
            extra = "欠けが少し多めです（線をしっかり・途切れないように）。"
        else:
            extra = "はみ出し・欠けのバランスは良いです。"
    else:
        extra = ""

    return (base + (" " + extra if extra else "")).strip()


# 結果画面
def result(request, submission_id: int):
    sub = get_object_or_404(Submission, id=submission_id)

    score_value = float(sub.score) if sub.score is not None else None
    detail = sub.detail_json if sub.detail_json else {}

    rank = _rank_from_score(score_value) if score_value is not None else "-"
    if detail.get("line_detection_error"):
        comment = _comment_from_detail(0.0, detail)
    else:
        comment = _comment_from_detail(score_value, detail) if score_value is not None else "まだ採点されていません。"

    return render(request, "scorer/result.html", {
        "sub": sub,
        "current_sample": _current_sample(request, sub.sample.writing_type),
        "writing_type_label": sub.sample.get_writing_type_display(),
        "rank": rank,
        "comment": comment,
    })
