from django.db import models


class Sample(models.Model):
    class WritingType(models.TextChoices):
        BRUSH = "brush", "毛筆"
        PENCIL = "pencil", "硬筆"

    title = models.CharField(max_length=200, blank=True)
    image = models.ImageField(upload_to="samples/")
    writing_type = models.CharField(
        max_length=10,
        choices=WritingType.choices,
        default=WritingType.BRUSH,
    )
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.title or f"Sample {self.id}"


class Submission(models.Model):
    sample = models.ForeignKey(Sample, on_delete=models.CASCADE, related_name="submissions")
    image = models.ImageField(upload_to="submissions/")

    # 手動位置合わせパラメータ
    tx = models.FloatField(default=0.0)      # px
    ty = models.FloatField(default=0.0)      # px
    scale = models.FloatField(default=1.0)   # 1.0 = 100%
    rotate = models.FloatField(default=0.0)  # degrees

    # 採点結果
    score = models.FloatField(null=True, blank=True)
    detail_json = models.JSONField(null=True, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)
