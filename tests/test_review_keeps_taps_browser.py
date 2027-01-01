"""Browser check (D253): leaving a group half done and coming back keeps the squares tapped out. Needs Playwright for Python,
as test_phone_resend_browser.py says."""

from tests.test_annotate_cleanup import cu   # noqa: F401  (the fixture)
from tests.test_phone_resend_browser import page  # noqa: F401  (the fixture)
from tests.test_review_one_class import fill


def test_tapped_out_squares_are_still_out_after_clean_up_and_back(page):  # noqa: F811
    pg, folder = page
    fill(folder).close()
    pg.reload()
    n = pg.locator('input[name="m"]').count()
    assert n > 1
    pg.locator(".rv-g label").first.click()
    assert pg.locator('input[name="m"]:checked').count() == n - 1
    pg.click("#back")
    pg.wait_for_url("**/summary")
    pg.get_by_text("Review", exact=True).first.click()
    pg.wait_for_selector(".rv-g")
    assert pg.locator('input[name="m"]:checked').count() == n - 1
