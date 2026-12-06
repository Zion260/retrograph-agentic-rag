from __future__ import annotations

import pytest

from retrograph.services.chat import ChatService


@pytest.mark.parametrize(
    "query,expected_doc,expected_section",
    [
        ("七天无理由退货", "kb-return-001", "七天无理由退货"),
        ("质量有问题还能换吗", "kb-return-001", "质量问题退换"),
        ("退款多久到账", "kb-return-001", "退款到账时间"),
        ("电子发票怎么开", "kb-payment-001", "电子发票"),
        ("价保规则是什么", ("kb-promo-001", "kb-payment-001"), ("价格保护", "价保规则")),
        ("耳机续航怎么样", "kb-airpro2-001", "续航与充电"),
        ("咖啡机怎么清洗", "kb-coffee-001", "清洁与保养"),
        ("手表能戴着游泳吗", "kb-watch-001", "防水与佩戴"),
        ("笔记本有几个接口", "kb-laptop-001", "接口与扩展"),
        ("门锁怎么安装", "kb-lock-001", "安装服务"),
        ("物流长时间不更新", "kb-order-001", "物流长时间不更新"),
        ("会员积分怎么用", "kb-member-001", "积分规则"),
    ],
)
def test_retrieves_expected_section(service: ChatService, query, expected_doc, expected_section):
    hits = service.retriever.search(query, top_k=4)
    assert hits, query
    top = hits[0]
    expected_docs = {expected_doc} if isinstance(expected_doc, str) else set(expected_doc)
    expected_sections = (
        {expected_section} if isinstance(expected_section, str) else set(expected_section)
    )
    assert top.metadata["doc_id"] in expected_docs, [h.metadata["doc_id"] for h in hits]
    assert top.metadata["section"] in expected_sections
    assert top.score >= 0.45


def test_parent_child_metadata(service: ChatService):
    hits = service.retriever.search("退货退款", top_k=2)
    assert hits
    hit = hits[0]
    assert hit.metadata["parent_id"].endswith(tuple(f"#s{i}" for i in range(100)))
    assert hit.metadata["parent_text"]
    assert hit.metadata["chunk_id"].rsplit("#c", 1)[0] == hit.metadata["parent_id"]


def test_product_filter_keeps_other_manuals_out(service: ChatService):
    hits = service.retriever.search("续航", top_k=5, product_id="WAT-S3-GRY")
    assert hits
    assert all("WAT-S3-GRY" in hit.metadata.get("product_ids", []) for hit in hits)


def test_hybrid_has_dense_and_sparse_scores(service: ChatService):
    hit = service.retriever.search("电子发票", top_k=1)[0]
    assert 0 <= hit.dense_score <= 1
    assert 0 <= hit.sparse_score <= 1
    assert hit.citation(1)["id"]
