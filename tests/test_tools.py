from __future__ import annotations

from retrograph.services import commerce


def test_order_is_masked_and_scoped():
    result = commerce.get_order("u_1001", "ORD20261121002")
    assert result["ok"]
    order = result["order"]
    assert order["phone_masked"].startswith("138")
    assert "****" in order["phone_masked"]
    assert order["address_masked"].endswith("****")
    assert "address" not in order
    assert "phone" not in order
    assert order["items"][0]["sku"] == "WAT-S3-GRY"


def test_other_customer_order_is_hidden():
    result = commerce.get_order("u_1001", "ORD20261101007")
    assert result["ok"] is False
    assert result["error"] == "order_not_found"


def test_return_eligible_within_seven_days():
    result = commerce.check_return_eligibility("u_1001", "ORD20261121002", "不想要了")
    assert result["ok"]
    assert result["eligible"] is True
    assert result["type"] == "七天无理由退货"
    assert result["days_since_delivery"] <= 7


def test_no_reason_expired_but_quality_still_supported():
    no_reason = commerce.check_return_eligibility("u_1001", "ORD20261105003", "不想要了")
    assert no_reason["eligible"] is False
    assert "七天无理由" in no_reason["verdict"]

    quality = commerce.check_return_eligibility("u_1001", "ORD20261105003", "机器漏水，有质量问题")
    assert quality["eligible"] is True
    assert quality["type"] == "质量问题退换"


def test_in_transit_order_cannot_be_returned():
    result = commerce.check_return_eligibility("u_1001", "ORD20261118001", "不想要了")
    assert result["eligible"] is False
    assert result["type"] == "未签收"


def test_out_of_stock_product():
    result = commerce.check_inventory(sku="HUM-WARM-01")
    assert result["ok"]
    assert result["in_stock"] is False
    assert result["stock"] == 0


def test_latest_order_for_product():
    assert commerce.latest_order_id_for_product("u_1001", "耳机") == "ORD20261118001"
    assert commerce.latest_order_id_for_product("u_1001", "手表") == "ORD20261121002"


def test_create_ticket():
    result = commerce.create_ticket(
        "u_1001",
        "S-TEST",
        "测试工单",
        "用户要求人工处理",
        priority="high",
    )
    assert result["ok"]
    assert result["ticket_id"].startswith("TK")
    assert result["priority"] == "high"
