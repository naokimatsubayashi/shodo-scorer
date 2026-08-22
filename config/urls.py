"""
URL configuration for config project.
"""

from django.contrib import admin
from django.urls import path, include, re_path
from django.conf import settings
from django.views.static import serve


urlpatterns = [
    # Django管理画面
    path("admin/", admin.site.urls),

    # 習字採点アプリ
    path("", include("scorer.urls")),

    # アップロードされた画像（media）の配信
    # Render本番環境でも画像を表示できるようにする
    re_path(
        r"^media/(?P<path>.*)$",
        serve,
        {
            "document_root": settings.MEDIA_ROOT,
        },
    ),
]