from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, SimpleTestCase, TestCase, override_settings
from django.urls import reverse

from .models import Sample, Submission
from .scoring import score_overlap
from .scoring_pencil import score_pencil


class PencilScoringTests(SimpleTestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.sample_path = Path(self.temp_dir.name) / "sample.png"
        self.submission_path = Path(self.temp_dir.name) / "submission.png"

        self.sample = np.full((256, 256, 3), 255, dtype=np.uint8)
        cv2.line(self.sample, (70, 35), (70, 220), (0, 0, 0), 3)
        cv2.line(self.sample, (70, 120), (180, 120), (0, 0, 0), 3)
        self._write_image(self.sample_path, self.sample)

    def _write_image(self, path, image):
        success, encoded = cv2.imencode(".png", image)
        self.assertTrue(success)
        encoded.tofile(str(path))

    def _score(self, tx=0, submission=None, scale=1):
        if submission is None:
            submission = self.sample
        self._write_image(self.submission_path, submission)
        return score_pencil(
            str(self.sample_path),
            str(self.submission_path),
            tx=tx,
            ty=0,
            scale=scale,
            rotate=0,
        )

    def test_exact_match_scores_100(self):
        score, detail = self._score()

        self.assertEqual(score, 100.0)
        self.assertEqual(detail["missing_score"], 100.0)
        self.assertEqual(detail["extra_score"], 100.0)

    def test_character_score_is_independent_of_whole_page_position(self):
        small_offset_score, _ = self._score(tx=2)
        large_offset_score, _ = self._score(tx=30)

        self.assertEqual(small_offset_score, large_offset_score)
        self.assertGreaterEqual(small_offset_score, 90.0)

    def test_missing_and_extra_strokes_are_reported_separately(self):
        missing = np.full_like(self.sample, 255)
        cv2.line(missing, (70, 35), (70, 220), (0, 0, 0), 3)
        extra = self.sample.copy()
        cv2.line(extra, (205, 35), (205, 220), (0, 0, 0), 3)

        missing_total, missing_detail = self._score(submission=missing)
        extra_total, extra_detail = self._score(submission=extra)

        self.assertLess(missing_total, 100.0)
        self.assertLess(missing_detail["missing_score"], 100.0)
        self.assertEqual(missing_detail["extra_score"], 100.0)
        self.assertLess(extra_total, 100.0)
        self.assertEqual(extra_detail["missing_score"], 100.0)
        self.assertLess(extra_detail["extra_score"], 100.0)

    def test_faint_single_pixel_line_on_shaded_paper(self):
        shade = np.linspace(200, 245, 256, dtype=np.uint8)
        paper = np.broadcast_to(shade[None, :, None], self.sample.shape).copy()
        writing = paper.copy()
        writing[35:221, 70, :] -= 15
        self._write_image(self.sample_path, writing)

        score, detail = self._score(tx=2, submission=writing)

        self.assertGreaterEqual(score, 95.0)
        self.assertEqual(detail["reference_writing_size_px"], 186)

    def test_translating_blank_gray_paper_does_not_create_a_line(self):
        score, detail = self._score(tx=40, submission=np.full_like(self.sample, 185))

        self.assertEqual(score, 0.0)
        self.assertEqual(detail["line_detection_error"], "submission")

    def test_shrinking_keeps_thin_strokes_between_pixels(self):
        reference = np.full_like(self.sample, 255)
        submission = reference.copy()
        cv2.line(reference, (88, 78), (88, 178), (210, 210, 210), 1)
        cv2.line(submission, (49, 28), (49, 228), (210, 210, 210), 1)
        self._write_image(self.sample_path, reference)

        score, detail = self._score(submission=submission, scale=0.5)

        self.assertIsNone(detail["line_detection_error"])
        self.assertGreaterEqual(score, 95.0)

    def test_proportional_offsets_are_consistent_for_large_photos(self):
        regular_score, _ = self._score(tx=10)
        enlarged = cv2.resize(self.sample, (2048, 2048), interpolation=cv2.INTER_NEAREST)
        self._write_image(self.sample_path, enlarged)
        enlarged_score, _ = self._score(tx=80, submission=enlarged)

        self.assertAlmostEqual(regular_score, enlarged_score, delta=2.0)

    def test_characters_are_compared_individually_with_missing_characters_penalized(self):
        def make_writing(shift_one=False, omit_one=False, different_one=False):
            image = np.full((400, 650, 3), 255, dtype=np.uint8)
            for row, text in enumerate(("ABC", "DEF")):
                for column, character in enumerate(text):
                    if omit_one and row == 0 and column == 1:
                        continue
                    if different_one and row == 0 and column == 1:
                        character = "Z"
                    y = 110 + row * 175
                    if shift_one and row == 0 and column == 1:
                        y += 35
                    cv2.putText(
                        image,
                        character,
                        (90 + column * 170, y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        2,
                        (0, 0, 0),
                        4,
                        cv2.LINE_AA,
                    )
            return image

        self._write_image(self.sample_path, make_writing())
        aligned, aligned_detail = self._score(submission=make_writing())
        shifted, shifted_detail = self._score(submission=make_writing(shift_one=True))
        missing, missing_detail = self._score(submission=make_writing(omit_one=True))
        different, _ = self._score(submission=make_writing(different_one=True))

        self.assertEqual(aligned_detail["reference_character_count"], 6)
        self.assertEqual(shifted_detail["submission_character_count"], 6)
        self.assertAlmostEqual(aligned, shifted, delta=2.0)
        self.assertEqual(missing_detail["submission_character_count"], 5)
        self.assertLess(missing, shifted)
        self.assertLess(different, aligned)

        vertical_reference = cv2.rotate(make_writing(), cv2.ROTATE_90_COUNTERCLOCKWISE)
        vertical_shifted = cv2.rotate(
            make_writing(shift_one=True), cv2.ROTATE_90_COUNTERCLOCKWISE,
        )
        self._write_image(self.sample_path, vertical_reference)
        vertical_score, vertical_detail = self._score(submission=vertical_shifted)
        self.assertEqual(vertical_detail["reference_character_count"], 6)
        self.assertEqual(vertical_detail["submission_character_count"], 6)
        self.assertAlmostEqual(vertical_score, aligned, delta=2.0)

    def test_large_single_character_is_not_removed_as_a_paper_line(self):
        writing = np.full((1000, 1000, 3), 255, dtype=np.uint8)
        cv2.line(writing, (250, 500), (750, 500), (0, 0, 0), 5)
        cv2.line(writing, (500, 250), (500, 750), (0, 0, 0), 5)
        self._write_image(self.sample_path, writing)

        score, detail = self._score(submission=writing)

        self.assertEqual(score, 100.0)
        self.assertEqual(detail["reference_character_count"], 1)


@override_settings(DEBUG=True, SECURE_SSL_REDIRECT=False)
class WritingModeTests(TestCase):
    def setUp(self):
        media_dir = TemporaryDirectory()
        self.addCleanup(media_dir.cleanup)
        self.enterContext(self.settings(MEDIA_ROOT=media_dir.name))
        writing = np.full((160, 192, 3), 255, dtype=np.uint8)
        cv2.line(writing, (44, 25), (44, 135), (0, 0, 0), 3)
        cv2.line(writing, (44, 70), (140, 70), (0, 0, 0), 3)
        _, encoded = cv2.imencode(".png", writing)
        self.photo = encoded.tobytes()

    def _photo_upload(self):
        return SimpleUploadedFile("writing.png", self.photo, content_type="image/png")

    def _submit_photo(self, sample):
        submit_url = reverse("submit", args=[sample.pk])
        response = self.client.post(submit_url, {"image": self._photo_upload()})
        self.assertRedirects(response, submit_url)
        return sample.submissions.get()

    def test_top_and_sample_lists_offer_both_modes(self):
        brush = Sample.objects.create(title="Brush reference", image="samples/brush.png")
        pencil = Sample.objects.create(
            title="Pencil reference",
            image="samples/pencil.png",
            writing_type=Sample.WritingType.PENCIL,
        )
        select_url = reverse("sample_select")

        top = self.client.get(reverse("top"))
        self.assertContains(top, reverse("writing_start", args=["brush"]))
        self.assertContains(top, reverse("writing_start", args=["pencil"]))
        self.assertQuerySetEqual(self.client.get(select_url).context["samples"], [brush])
        self.assertQuerySetEqual(
            self.client.get(select_url, {"mode": "pencil"}).context["samples"],
            [pencil],
        )

    def test_pencil_registration_through_result(self):
        response = self.client.post(reverse("sample_new"), {
            "title": "Pencil reference",
            "writing_type": "pencil",
            "image": self._photo_upload(),
        })
        self.assertRedirects(response, f"{reverse('sample_select')}?mode=pencil")
        sample = Sample.objects.get(title="Pencil reference")
        self.assertEqual(sample.writing_type, Sample.WritingType.PENCIL)
        submission = self._submit_photo(sample)

        response = self.client.post(
            reverse("score", args=[submission.pk]),
            {"tx": 0, "ty": 0, "scale": 1, "rotate": 0},
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["score"], 100.0)
        self.assertEqual(data["detail"]["position_score"], 100.0)
        self.assertEqual(Submission.objects.get(pk=submission.pk).score, 100.0)
        result = self.client.get(data["redirect"])
        self.assertContains(result, "硬筆の採点結果")
        self.assertContains(result, "100点満点")
        self.assertContains(result, "余分な線の少なさ")

    def test_brush_still_passes_alignment_to_the_overlap_score(self):
        response = self.client.post(reverse("sample_new"), {
            "title": "Brush reference",
            "image": self._photo_upload(),
        })
        self.assertRedirects(response, f"{reverse('sample_select')}?mode=brush")
        sample = Sample.objects.get(title="Brush reference")
        self.assertEqual(sample.writing_type, Sample.WritingType.BRUSH)
        submission = self._submit_photo(sample)
        alignment = {"tx": 7.0, "ty": -9.0, "scale": 1.08, "rotate": -6.0}
        expected_score, expected_detail = score_overlap(sample.image.path, submission.image.path, **alignment)

        response = self.client.post(
            reverse("score", args=[submission.pk]),
            alignment,
            content_type="application/json",
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["score"], expected_score)
        self.assertEqual(response.json()["detail"], expected_detail)
        result = self.client.get(response.json()["redirect"])
        self.assertContains(result, "毛筆の採点結果")

    def test_two_button_flow_can_score_repeated_works_for_both_modes(self):
        for writing_type in ("brush", "pencil"):
            with self.subTest(writing_type=writing_type):
                start_url = reverse("writing_start", args=[writing_type])
                initial = self.client.get(start_url)
                self.assertContains(initial, "お手本を入力する")
                self.assertContains(initial, "作品を入力する")
                if writing_type == "pencil":
                    self.assertContains(initial, "文字を一つずつ比べて採点します")

                response = self.client.post(
                    reverse("set_current_sample", args=[writing_type]),
                    {"image": self._photo_upload()},
                )
                self.assertRedirects(response, start_url)
                sample = Sample.objects.latest("id")
                self.assertEqual(sample.writing_type, writing_type)
                page = self.client.get(start_url)
                self.assertEqual(page.context["sample"], sample)
                self.assertContains(page, sample.image.url)

                upload_url = reverse("create_submission", args=[writing_type])
                response = self.client.post(upload_url, {
                    "sample_id": sample.id,
                    "image": self._photo_upload(),
                })
                submission = sample.submissions.latest("id")
                align_url = f"{reverse('submit', args=[sample.id])}?submission={submission.id}"
                self.assertRedirects(response, align_url)
                alignment = self.client.get(align_url)
                self.assertContains(alignment, f'data-submission-id="{submission.id}"')
                self.assertNotContains(alignment, "写真を送る")

                score = self.client.post(
                    reverse("score", args=[submission.id]),
                    {"tx": 0, "ty": 0, "scale": 1, "rotate": 0},
                    content_type="application/json",
                )
                self.assertEqual(score.status_code, 200)
                self.assertEqual(score.json()["score"], 100.0)
                result = self.client.get(score.json()["redirect"])
                self.assertContains(result, "次の作品を入力する")
                self.assertContains(result, upload_url)

                self.client.post(upload_url, {
                    "sample_id": sample.id,
                    "image": self._photo_upload(),
                })
                self.assertEqual(sample.submissions.count(), 2)
                original_alignment = self.client.get(align_url)
                self.assertContains(original_alignment, f'data-submission-id="{submission.id}"')

    def test_blank_pencil_photo_does_not_receive_a_score_or_rank(self):
        sample = Sample.objects.create(
            title="Pencil reference",
            writing_type=Sample.WritingType.PENCIL,
            image=self._photo_upload(),
        )
        blank = np.full((160, 192, 3), 255, dtype=np.uint8)
        _, encoded = cv2.imencode(".png", blank)
        submission = Submission.objects.create(
            sample=sample,
            image=SimpleUploadedFile("blank.png", encoded.tobytes(), content_type="image/png"),
        )

        response = self.client.post(
            reverse("score", args=[submission.pk]),
            {"tx": 0, "ty": 0, "scale": 1, "rotate": 0},
            content_type="application/json",
        )

        self.assertIsNone(response.json()["score"])
        submission.refresh_from_db()
        self.assertIsNone(submission.score)
        result = self.client.get(response.json()["redirect"])
        self.assertContains(result, "採点できませんでした")
        self.assertContains(result, "作品の線を読み取れませんでした")
        self.assertNotContains(result, "ランク：D")

    def test_new_sample_replaces_current_sample_and_preserves_old_results(self):
        mode = "brush"
        sample_url = reverse("set_current_sample", args=[mode])
        work_url = reverse("create_submission", args=[mode])
        start_url = reverse("writing_start", args=[mode])
        self.client.post(sample_url, {"image": self._photo_upload()})
        old_sample = Sample.objects.latest("id")
        self.client.post(work_url, {"sample_id": old_sample.id, "image": self._photo_upload()})
        old_submission = old_sample.submissions.get()

        self.client.post(sample_url, {"image": self._photo_upload()})
        new_sample = Sample.objects.latest("id")
        self.assertNotEqual(old_sample.id, new_sample.id)
        self.assertEqual(self.client.get(start_url).context["sample"], new_sample)
        self.assertTrue(Submission.objects.filter(id=old_submission.id).exists())
        self.assertEqual(self.client.get(reverse("result", args=[old_submission.id])).status_code, 200)

        stale_upload = self.client.post(work_url, {
            "sample_id": old_sample.id,
            "image": self._photo_upload(),
        })
        self.assertRedirects(stale_upload, start_url)
        self.assertEqual(old_sample.submissions.count(), 1)
        self.assertEqual(new_sample.submissions.count(), 0)

        self.client.post(work_url, {"sample_id": new_sample.id, "image": self._photo_upload()})
        self.assertEqual(new_sample.submissions.count(), 1)

    def test_samples_are_independent_between_browsers_and_modes(self):
        other_client = Client()
        brush_url = reverse("set_current_sample", args=["brush"])
        pencil_url = reverse("set_current_sample", args=["pencil"])
        self.client.post(brush_url, {"image": self._photo_upload()})
        brush = Sample.objects.latest("id")
        self.client.post(pencil_url, {"image": self._photo_upload()})
        pencil = Sample.objects.latest("id")
        other_client.post(brush_url, {"image": self._photo_upload()})
        other_brush = Sample.objects.latest("id")

        self.assertEqual(self.client.get(reverse("writing_start", args=["brush"])).context["sample"], brush)
        self.assertEqual(self.client.get(reverse("writing_start", args=["pencil"])).context["sample"], pencil)
        self.assertEqual(other_client.get(reverse("writing_start", args=["brush"])).context["sample"], other_brush)
        self.assertIsNone(other_client.get(reverse("writing_start", args=["pencil"])).context["sample"])

    def test_invalid_photo_keeps_the_existing_sample(self):
        sample_url = reverse("set_current_sample", args=["pencil"])
        start_url = reverse("writing_start", args=["pencil"])
        self.client.post(sample_url, {"image": self._photo_upload()})
        sample = Sample.objects.latest("id")
        bad_photo = SimpleUploadedFile("invalid.png", b"not an image", content_type="image/png")

        response = self.client.post(sample_url, {"image": bad_photo}, follow=True)
        self.assertRedirects(response, start_url)
        self.assertContains(response, "写真を読み取れませんでした")
        self.assertEqual(response.context["sample"], sample)
        self.assertEqual(Sample.objects.count(), 1)
