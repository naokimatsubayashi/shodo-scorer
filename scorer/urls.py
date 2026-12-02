from django.urls import path
from django.views.generic import TemplateView
from . import views

urlpatterns = [
    # 入口
    path("", views.top, name="top"),

    # PWA用 Service Worker
    path(
        "service-worker.js",
        TemplateView.as_view(
            template_name="scorer/service-worker.js",
            content_type="application/javascript",
        ),
        name="service_worker",
    ),

    # 先生 / 子ども
    path("sample/new/", views.sample_new, name="sample_new"),
    path("sample/select/", views.sample_select, name="sample_select"),

    path("write/<str:writing_type>/", views.writing_start, name="writing_start"),
    path("write/<str:writing_type>/sample/", views.set_current_sample, name="set_current_sample"),
    path("write/<str:writing_type>/submission/", views.create_submission, name="create_submission"),

    # （任意）旧home画面（残しておくと便利）
    path("home/", views.home, name="home"),

    # 採点フロー
    path("submit/<int:sample_id>/", views.submit, name="submit"),
    path("score/<int:submission_id>/", views.score, name="score"),
    path("result/<int:submission_id>/", views.result, name="result"),
]
