from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ("scorer", "0001_initial"),
    ]

    operations = [
        migrations.AddField(
            model_name="sample",
            name="writing_type",
            field=models.CharField(
                choices=[("brush", "毛筆"), ("pencil", "硬筆")],
                default="brush",
                max_length=10,
            ),
        ),
    ]
