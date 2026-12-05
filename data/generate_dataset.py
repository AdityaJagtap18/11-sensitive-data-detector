"""Synthetic customer support dataset generator with exact character-offset annotations.

Generates 120 realistic, non-real customer support messages across diverse styles,
multi-entity combinations, single-entity messages, clean non-PII tickets, and
deliberately ambiguous/difficult edge cases for Presidio evaluation.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

from config import DATA_DIR, GROUND_TRUTH_PATH, SYNTHETIC_CSV_PATH

Segment = str | tuple[str, str]


def build_annotated_record(
    record_id: str,
    category: str,
    segments: Sequence[Segment],
) -> dict[str, object]:
    """Assemble text from segments and compute exact character-level ground truth."""
    parts: list[str] = []
    entities: list[dict[str, object]] = []
    cursor = 0

    for seg in segments:
        if isinstance(seg, str):
            parts.append(seg)
            cursor += len(seg)
        elif isinstance(seg, tuple) and len(seg) == 2:
            entity_type, value = seg
            start = cursor
            end = cursor + len(value)
            parts.append(value)
            entities.append(
                {
                    "entity_type": entity_type,
                    "start": start,
                    "end": end,
                    "expected_value": value,
                }
            )
            cursor = end
        else:
            raise ValueError(f"Invalid segment: {seg!r}")

    text = "".join(parts)
    # Validate every offset strictly before returning
    for ent in entities:
        s, e = int(ent["start"]), int(ent["end"])
        assert text[s:e] == ent["expected_value"], (
            f"Offset validation failed for {record_id}: "
            f"{text[s:e]!r} != {ent['expected_value']!r}"
        )

    return {
        "record_id": record_id,
        "category": category,
        "text": text,
        "entities": entities,
    }


def _dataset_specs() -> list[tuple[str, str, list[Segment]]]:
    """Return 120 diverse synthetic ticket specifications."""
    specs: list[tuple[str, str, list[Segment]]] = [
        # --- Formal multi-entity support requests (1-25) ---
        (
            "TKT-001",
            "formal_multi",
            [
                "Dear Support Team, my name is ",
                ("PERSON", "Rahul Sharma"),
                " and my account ",
                ("ACCOUNT_ID", "ACC-2026-001"),
                " has been billed twice. Please reach me at ",
                ("EMAIL_ADDRESS", "rahul.sharma@example.com"),
                " or ",
                ("PHONE_NUMBER", "+91 9876543210"),
                ". I am writing from ",
                ("LOCATION", "Pune"),
                ", ",
                ("LOCATION", "Maharashtra"),
                ".",
            ],
        ),
        (
            "TKT-002",
            "formal_multi",
            [
                "Hello, I am ",
                ("PERSON", "Priya Nair"),
                " (Customer ID: ",
                ("ACCOUNT_ID", "CUST-102938"),
                "). Kindly update my registered address in ",
                ("LOCATION", "Kochi"),
                " and confirm via ",
                ("EMAIL_ADDRESS", "priya.nair@samplemail.in"),
                " or mobile ",
                ("PHONE_NUMBER", "+91-98450-11223"),
                ".",
            ],
        ),
        (
            "TKT-003",
            "formal_multi",
            [
                "To Billing Desk, Account ",
                ("ACCOUNT_ID", "ACCT-449201"),
                " belonging to ",
                ("PERSON", "Vikramaditya Rao"),
                " in ",
                ("LOCATION", "Bengaluru"),
                " requires a GST invoice copy sent to ",
                ("EMAIL_ADDRESS", "vikram.rao@corp-demo.org"),
                ". Callback number: ",
                ("PHONE_NUMBER", "+91 9900112233"),
                ".",
            ],
        ),
        (
            "TKT-004",
            "formal_multi",
            [
                "Good morning, ",
                ("PERSON", "Ananya Chatterjee"),
                " here from ",
                ("LOCATION", "Kolkata"),
                ". My subscriber reference is ",
                ("ACCOUNT_ID", "SUB-2025-8841"),
                ". Please call my landline ",
                ("PHONE_NUMBER", "033-24567890"),
                " or write to ",
                ("EMAIL_ADDRESS", "ananya.c@demo-mail.net"),
                ".",
            ],
        ),
        (
            "TKT-005",
            "formal_multi",
            [
                "Subject: KYC Re-verification for ",
                ("ACCOUNT_ID", "ACC-2026-104"),
                ". Applicant: ",
                ("PERSON", "Siddharth Kulkarni"),
                ", City: ",
                ("LOCATION", "Nagpur"),
                ", Phone: ",
                ("PHONE_NUMBER", "09823012345"),
                ", Email: ",
                ("EMAIL_ADDRESS", "siddharth.k@fictional.co.in"),
                ".",
            ],
        ),
        (
            "TKT-006",
            "formal_multi",
            [
                "Respected Sir/Madam, I am ",
                ("PERSON", "Meera Iyer"),
                " residing in ",
                ("LOCATION", "Chennai"),
                ". My profile ",
                ("ACCOUNT_ID", "CUST-774120"),
                " shows an expired card. Contact me on ",
                ("PHONE_NUMBER", "+91 9444012345"),
                " or ",
                ("EMAIL_ADDRESS", "meera.iyer@example.org"),
                ".",
            ],
        ),
        (
            "TKT-007",
            "formal_multi",
            [
                "Requesting password reset for ",
                ("PERSON", "Rohan Deshmukh"),
                ", account ",
                ("ACCOUNT_ID", "CID-550192"),
                ". Primary email ",
                ("EMAIL_ADDRESS", "rohan.d@testdomain.in"),
                " is inaccessible; call ",
                ("PHONE_NUMBER", "+91-20-25678901"),
                " in ",
                ("LOCATION", "Pune"),
                ".",
            ],
        ),
        (
            "TKT-008",
            "formal_multi",
            [
                "Hello Support, ",
                ("PERSON", "Neha Agarwal"),
                " requesting plan upgrade on ",
                ("ACCOUNT_ID", "ACC-2025-992"),
                ". Reachable at ",
                ("PHONE_NUMBER", "+91 9811223344"),
                " from ",
                ("LOCATION", "New Delhi"),
                " or ",
                ("EMAIL_ADDRESS", "neha.agarwal@demo.com"),
                ".",
            ],
        ),
        (
            "TKT-009",
            "formal_multi",
            [
                "Kindly cancel auto-renewal for customer ",
                ("PERSON", "Arvind Krishnan"),
                " (",
                ("ACCOUNT_ID", "MEM-33819"),
                ") located in ",
                ("LOCATION", "Hyderabad"),
                ". Send confirmation to ",
                ("EMAIL_ADDRESS", "arvind.k@example.net"),
                " or ",
                ("PHONE_NUMBER", "+91 9701234567"),
                ".",
            ],
        ),
        (
            "TKT-010",
            "formal_multi",
            [
                "Dear Team, I, ",
                ("PERSON", "Kavita Joshi"),
                ", noticed unauthorized login attempts on ",
                ("ACCOUNT_ID", "ACC-2026-412"),
                " from outside ",
                ("LOCATION", "Jaipur"),
                ". Please call ",
                ("PHONE_NUMBER", "91 9829012345"),
                " or email ",
                ("EMAIL_ADDRESS", "kavita.joshi@mockmail.in"),
                ".",
            ],
        ),
        (
            "TKT-011",
            "formal_multi",
            [
                "Please escalate ticket for ",
                ("PERSON", "Deepak Verma"),
                ", ",
                ("ACCOUNT_ID", "CUST-889012"),
                ". Branch city is ",
                ("LOCATION", "Lucknow"),
                ". Direct phone: ",
                ("PHONE_NUMBER", "+91 9935011223"),
                ", email: ",
                ("EMAIL_ADDRESS", "deepak.verma@sample.co"),
                ".",
            ],
        ),
        (
            "TKT-012",
            "formal_multi",
            [
                "Hi, this is ",
                ("PERSON", "Sneha Reddy"),
                " regarding refund under ",
                ("ACCOUNT_ID", "ACCT-2026-778"),
                ". My office is in ",
                ("LOCATION", "Visakhapatnam"),
                ". You may reach me at ",
                ("EMAIL_ADDRESS", "sneha.reddy@example.com"),
                " or ",
                ("PHONE_NUMBER", "0891-2554321"),  # intentionally non-metro STD for realistic edge test
            ],
        ),
        (
            "TKT-013",
            "formal_multi",
            [
                "Account closure confirmation requested by ",
                ("PERSON", "Manish Tiwari"),
                " for ",
                ("ACCOUNT_ID", "UID-409182"),
                " in ",
                ("LOCATION", "Bhopal"),
                ". Phone: ",
                ("PHONE_NUMBER", "+91 9425012345"),
                ", Email: ",
                ("EMAIL_ADDRESS", "manish.tiwari@demo.org"),
                ".",
            ],
        ),
        (
            "TKT-014",
            "formal_multi",
            [
                "Dear Customer Care, ",
                ("PERSON", "Pooja Malhotra"),
                " writing from ",
                ("LOCATION", "Chandigarh"),
                ". Reference ",
                ("ACCOUNT_ID", "ACC-2026-509"),
                ". Please text ",
                ("PHONE_NUMBER", "+91 9814012345"),
                " or email ",
                ("EMAIL_ADDRESS", "pooja.m@example.in"),
                ".",
            ],
        ),
        (
            "TKT-015",
            "formal_multi",
            [
                "Onboarding issue reported by ",
                ("PERSON", "Suresh Menon"),
                " (",
                ("ACCOUNT_ID", "CLI-991204"),
                ") based in ",
                ("LOCATION", "Thiruvananthapuram"),
                ". Alternate contact ",
                ("EMAIL_ADDRESS", "suresh.menon@testmail.org"),
                " and ",
                ("PHONE_NUMBER", "+91-94470-99887"),
                ".",
            ],
        ),
        (
            "TKT-016",
            "formal_multi",
            [
                "Tax certificate needed for ",
                ("PERSON", "Ritu Kapoor"),
                ", Account ",
                ("ACCOUNT_ID", "ACC-2024-882"),
                ", ",
                ("LOCATION", "Mumbai"),
                ". Dispatch to ",
                ("EMAIL_ADDRESS", "ritu.kapoor@fictional.com"),
                " or call ",
                ("PHONE_NUMBER", "022-26543210"),
                ".",
            ],
        ),
        (
            "TKT-017",
            "formal_multi",
            [
                "I am ",
                ("PERSON", "Karan Singhania"),
                " from ",
                ("LOCATION", "Gurugram"),
                ". Unable to download statements for ",
                ("ACCOUNT_ID", "CUST-301944"),
                ". Call ",
                ("PHONE_NUMBER", "+91 9810098100"),
                " or mail ",
                ("EMAIL_ADDRESS", "karan.s@example.co.in"),
                ".",
            ],
        ),
        (
            "TKT-018",
            "formal_multi",
            [
                "Support request from ",
                ("PERSON", "Divya Bansal"),
                " (",
                ("ACCOUNT_ID", "ACCT-712033"),
                ") in ",
                ("LOCATION", "Noida"),
                ". Mobile number is ",
                ("PHONE_NUMBER", "+91 9871122334"),
                " and email is ",
                ("EMAIL_ADDRESS", "divya.bansal@mock.org"),
                ".",
            ],
        ),
        (
            "TKT-019",
            "formal_multi",
            [
                "Please update nominee name to ",
                ("PERSON", "Harshvardhan Patel"),
                " on ",
                ("ACCOUNT_ID", "ACC-2026-331"),
                " registered at ",
                ("LOCATION", "Ahmedabad"),
                ". Reach ",
                ("PHONE_NUMBER", "+91 9825011223"),
                " or ",
                ("EMAIL_ADDRESS", "harsh.patel@demo.net"),
                ".",
            ],
        ),
        (
            "TKT-020",
            "formal_multi",
            [
                "Hello, ",
                ("PERSON", "Nandini Kulkarni"),
                " here. My ",
                ("ACCOUNT_ID", "CUST-661209"),
                " API key stopped working in ",
                ("LOCATION", "Pune"),
                ". Notify ",
                ("EMAIL_ADDRESS", "nandini.k@example.com"),
                " or ",
                ("PHONE_NUMBER", "+91 9765432109"),
                ".",
            ],
        ),
        (
            "TKT-021",
            "formal_multi",
            [
                "Shipment delay complaint by ",
                ("PERSON", "Rajeshwari Subramanian"),
                " for ",
                ("ACCOUNT_ID", "CID-784512"),
                " in ",
                ("LOCATION", "Coimbatore"),
                ". Contact: ",
                ("PHONE_NUMBER", "+91 9842211334"),
                ", ",
                ("EMAIL_ADDRESS", "raji.sub@sample.in"),
                ".",
            ],
        ),
        (
            "TKT-022",
            "formal_multi",
            [
                "Dear Billing Support, please waive late fee on ",
                ("ACCOUNT_ID", "ACC-2026-615"),
                " held by ",
                ("PERSON", "Amitabh Sen"),
                " in ",
                ("LOCATION", "Guwahati"),
                ". Email: ",
                ("EMAIL_ADDRESS", "amitabh.sen@example.org"),
                ", Mobile: ",
                ("PHONE_NUMBER", "09435012345"),
                ".",
            ],
        ),
        (
            "TKT-023",
            "formal_multi",
            [
                "My name is ",
                ("PERSON", "Shreya Bhattacharya"),
                " and I moved to ",
                ("LOCATION", "Indore"),
                ". Update account ",
                ("ACCOUNT_ID", "ACCT-556677"),
                " with phone ",
                ("PHONE_NUMBER", "+91 9826012345"),
                " and email ",
                ("EMAIL_ADDRESS", "shreya.b@demo-mail.com"),
                ".",
            ],
        ),
        (
            "TKT-024",
            "formal_multi",
            [
                "Urgent fraud alert for ",
                ("PERSON", "Gaurav Tripathi"),
                " (",
                ("ACCOUNT_ID", "CUST-442211"),
                ") near ",
                ("LOCATION", "Varanasi"),
                ". Call immediately at ",
                ("PHONE_NUMBER", "+91 9415098765"),
                " or email ",
                ("EMAIL_ADDRESS", "gaurav.t@example.in"),
                ".",
            ],
        ),
        (
            "TKT-025",
            "formal_multi",
            [
                "Kindly verify address proof for ",
                ("PERSON", "Tanvi Gokhale"),
                " in ",
                ("LOCATION", "Thane"),
                ", ",
                ("LOCATION", "Maharashtra"),
                ". Account ",
                ("ACCOUNT_ID", "ACC-2026-908"),
                ", email ",
                ("EMAIL_ADDRESS", "tanvi.g@sample.org"),
                ", phone ",
                ("PHONE_NUMBER", "+91 9820198201"),
                ".",
            ],
        ),
        # --- Informal / chatty / terse messages (26-50) ---
        (
            "TKT-026",
            "informal",
            [
                "hi team pls check my acct ",
                ("ACCOUNT_ID", "ACC-2026-019"),
                " login broken!! call me ",
                ("PHONE_NUMBER", "98765 43210"),
                " - ",
                ("PERSON", "Arjun Mehta"),
            ],
        ),
        (
            "TKT-027",
            "informal",
            [
                "hey, charged 2x today on ",
                ("ACCOUNT_ID", "CUST-901234"),
                ". ping me on whatsapp ",
                ("PHONE_NUMBER", "9811122233"),
                " or ",
                ("EMAIL_ADDRESS", "kunal99@mail-demo.com"),
                " thx",
            ],
        ),
        (
            "TKT-028",
            "informal",
            [
                "im in ",
                ("LOCATION", "Surat"),
                " rn and card declined lol. check ",
                ("ACCOUNT_ID", "ACC-2025-404"),
                " pls, email ",
                ("EMAIL_ADDRESS", "dev.joshi@example.com"),
            ],
        ),
        (
            "TKT-029",
            "informal",
            [
                "yo support, ",
                ("PERSON", "Rhea D'Souza"),
                " here. number changed to ",
                ("PHONE_NUMBER", "9822098220"),
                " pls update for ",
                ("ACCOUNT_ID", "MEM-88712"),
                ".",
            ],
        ),
        (
            "TKT-030",
            "informal",
            [
                "otp not coming on my phone ",
                ("PHONE_NUMBER", "9765012345"),
                "!! stuck in ",
                ("LOCATION", "Goa"),
                " airport pls help asap",
            ],
        ),
        (
            "TKT-031",
            "informal",
            [
                "hey can u send invoice to ",
                ("EMAIL_ADDRESS", "nikhil.rao88@example.in"),
                "? my cust id is ",
                ("ACCOUNT_ID", "CUST-334455"),
                " thx!",
            ],
        ),
        (
            "TKT-032",
            "informal",
            [
                "hi i'm ",
                ("PERSON", "rahul"),  # deliberately lowercase informal name (hard NER case)
                " from ",
                ("LOCATION", "pune"),  # deliberately lowercase city (hard NER case)
                ", call ",
                ("PHONE_NUMBER", "9890011223"),
                " about ",
                ("ACCOUNT_ID", "ACC-2026-077"),
            ],
        ),
        (
            "TKT-033",
            "informal",
            [
                "pls delete my old email ",
                ("EMAIL_ADDRESS", "old.tanya@sample.net"),
                " from ",
                ("ACCOUNT_ID", "ACCT-120098"),
                " asap - ",
                ("PERSON", "Tanya Kapoor"),
            ],
        ),
        (
            "TKT-034",
            "informal",
            [
                "delivery guy lost in ",
                ("LOCATION", "Whitefield"),
                ", ",
                ("LOCATION", "Bengaluru"),
                ". ask him to call ",
                ("PHONE_NUMBER", "9980123456"),
                "!",
            ],
        ),
        (
            "TKT-035",
            "informal",
            [
                "ugh app crashing after update :( acct ",
                ("ACCOUNT_ID", "SUB-445566"),
                " email ",
                ("EMAIL_ADDRESS", "samir.khan@demo.co.in"),
            ],
        ),
        (
            "TKT-036",
            "informal",
            [
                "need urgent callback ",
                ("PHONE_NUMBER", "+919820123456"),
                " regarding refund for ",
                ("PERSON", "Farhan Shaikh"),
                " in ",
                ("LOCATION", "Mumbai"),
            ],
        ),
        (
            "TKT-037",
            "informal",
            [
                "hello!! ",
                ("PERSON", "Ishita Roy"),
                " speaking, shifted to ",
                ("LOCATION", "Salt Lake"),
                ", ",
                ("LOCATION", "Kolkata"),
                ". mob ",
                ("PHONE_NUMBER", "9830012345"),
            ],
        ),
        (
            "TKT-038",
            "informal",
            [
                "password reset link expired again :/ send new one to ",
                ("EMAIL_ADDRESS", "varun.nair@test.org"),
                " for ",
                ("ACCOUNT_ID", "ACC-2026-221"),
            ],
        ),
        (
            "TKT-039",
            "informal",
            [
                "plz check why ",
                ("ACCOUNT_ID", "CUST-778899"),
                " got locked out while traveling in ",
                ("LOCATION", "Mysuru"),
                ". reach ",
                ("PHONE_NUMBER", "9845566778"),
            ],
        ),
        (
            "TKT-040",
            "informal",
            [
                "hey its ",
                ("PERSON", "Zoya Merchant"),
                ", pls mail receipt to ",
                ("EMAIL_ADDRESS", "zoya.m@example.com"),
                " thx a ton",
            ],
        ),
        (
            "TKT-041",
            "informal",
            [
                "wrong tax rate charged on ",
                ("ACCOUNT_ID", "ACCT-998811"),
                " im based in ",
                ("LOCATION", "Chandigarh"),
                " not ",
                ("LOCATION", "Delhi"),
            ],
        ),
        (
            "TKT-042",
            "informal",
            [
                "can u call ",
                ("PHONE_NUMBER", "98760 54321"),
                " after 5pm? - ",
                ("PERSON", "Nitin Gokhale"),
            ],
        ),
        (
            "TKT-043",
            "informal",
            [
                "bro my ",
                ("ACCOUNT_ID", "ACC-2026-812"),
                " dashboard is blank. email ",
                ("EMAIL_ADDRESS", "rohit.saini@demo.in"),
                " when fixed",
            ],
        ),
        (
            "TKT-044",
            "informal",
            [
                "hello from ",
                ("LOCATION", "Ranchi"),
                "! pls activate ",
                ("ACCOUNT_ID", "CID-112233"),
                " for ",
                ("PERSON", "Pallavi Sinha"),
                " ph ",
                ("PHONE_NUMBER", "9431122334"),
            ],
        ),
        (
            "TKT-045",
            "informal",
            [
                "app says invalid mobile for ",
                ("PHONE_NUMBER", "09811098110"),
                " pls fix for ",
                ("PERSON", "Yashwant Kulkarni"),
            ],
        ),
        (
            "TKT-046",
            "informal",
            [
                "hey, ",
                ("PERSON", "aditi sharma"),  # lowercase full name (hard NER case)
                " here, email ",
                ("EMAIL_ADDRESS", "aditi.sharma22@example.com"),
                " acct ",
                ("ACCOUNT_ID", "CUST-515151"),
            ],
        ),
        (
            "TKT-047",
            "informal",
            [
                "any update on ticket?? call ",
                ("PHONE_NUMBER", "91-9886012345"),
                " in ",
                ("LOCATION", "Mangaluru"),
            ],
        ),
        (
            "TKT-048",
            "informal",
            [
                "pls link ",
                ("EMAIL_ADDRESS", "work.kabir@sample.co"),
                " to ",
                ("ACCOUNT_ID", "ACC-2026-305"),
                " thanks - ",
                ("PERSON", "Kabir Kulkarni"),
            ],
        ),
        (
            "TKT-049",
            "informal",
            [
                "stuck at payment page in ",
                ("LOCATION", "Vadodara"),
                ", phone ",
                ("PHONE_NUMBER", "9824055667"),
                " id ",
                ("ACCOUNT_ID", "UID-665544"),
            ],
        ),
        (
            "TKT-050",
            "informal",
            [
                "hi ",
                ("PERSON", "Nisha Hegde"),
                " wants to pause ",
                ("ACCOUNT_ID", "SUB-909090"),
                " till next month, email ",
                ("EMAIL_ADDRESS", "nisha.h@mock.in"),
            ],
        ),
        # --- Multiple occurrences of the same entity type (51-65) ---
        (
            "TKT-051",
            "multi_same_type",
            [
                "Please transfer ownership from ",
                ("PERSON", "Aarav Malhotra"),
                " to ",
                ("PERSON", "Bhavna Malhotra"),
                " on account ",
                ("ACCOUNT_ID", "ACC-2026-111"),
                ".",
            ],
        ),
        (
            "TKT-052",
            "multi_same_type",
            [
                "Primary mobile ",
                ("PHONE_NUMBER", "+91 9876543210"),
                " is unreachable; please try alternate number ",
                ("PHONE_NUMBER", "+91 9822011223"),
                ".",
            ],
        ),
        (
            "TKT-053",
            "multi_same_type",
            [
                "Send billing alerts to both ",
                ("EMAIL_ADDRESS", "finance@acme-demo.in"),
                " and ",
                ("EMAIL_ADDRESS", "sanjay.gupta@example.com"),
                ".",
            ],
        ),
        (
            "TKT-054",
            "multi_same_type",
            [
                "I relocated from ",
                ("LOCATION", "Jaipur"),
                " to ",
                ("LOCATION", "Pune"),
                " and need my branch updated.",
            ],
        ),
        (
            "TKT-055",
            "multi_same_type",
            [
                "Merge old account ",
                ("ACCOUNT_ID", "ACC-2024-010"),
                " into new account ",
                ("ACCOUNT_ID", "ACC-2026-010"),
                " please.",
            ],
        ),
        (
            "TKT-056",
            "multi_same_type",
            [
                "Authorized contacts are ",
                ("PERSON", "Chirag Desai"),
                " (",
                ("PHONE_NUMBER", "+91 9825098250"),
                ") and ",
                ("PERSON", "Leena Desai"),
                " (",
                ("PHONE_NUMBER", "+91 9825098251"),
                ").",
            ],
        ),
        (
            "TKT-057",
            "multi_same_type",
            [
                "Courier pickup is in ",
                ("LOCATION", "Noida"),
                " and drop-off is in ",
                ("LOCATION", "Gurugram"),
                " for ",
                ("ACCOUNT_ID", "CUST-118822"),
                ".",
            ],
        ),
        (
            "TKT-058",
            "multi_same_type",
            [
                "Replace email ",
                ("EMAIL_ADDRESS", "tarun.old@example.org"),
                " with ",
                ("EMAIL_ADDRESS", "tarun.new@example.org"),
                " for ",
                ("PERSON", "Tarun Bhatia"),
                ".",
            ],
        ),
        (
            "TKT-059",
            "multi_same_type",
            [
                "Three team members need access: ",
                ("PERSON", "Swati Nair"),
                ", ",
                ("PERSON", "Pranav Kulkarni"),
                ", and ",
                ("PERSON", "Deepa Krishnan"),
                ".",
            ],
        ),
        (
            "TKT-060",
            "multi_same_type",
            [
                "Duplicate accounts ",
                ("ACCOUNT_ID", "CUST-100201"),
                " and ",
                ("ACCOUNT_ID", "CUST-100202"),
                " share email ",
                ("EMAIL_ADDRESS", "mohit.raina@sample.in"),
                ".",
            ],
        ),
        (
            "TKT-061",
            "multi_same_type",
            [
                "Office landline ",
                ("PHONE_NUMBER", "080-41234567"),
                " and mobile ",
                ("PHONE_NUMBER", "+91 9845098450"),
                " are both active in ",
                ("LOCATION", "Bengaluru"),
                ".",
            ],
        ),
        (
            "TKT-062",
            "multi_same_type",
            [
                "Our ",
                ("LOCATION", "Chennai"),
                " warehouse and ",
                ("LOCATION", "Hyderabad"),
                " hub report sync delays on ",
                ("ACCOUNT_ID", "ACCT-300400"),
                ".",
            ],
        ),
        (
            "TKT-063",
            "multi_same_type",
            [
                "CC ",
                ("EMAIL_ADDRESS", "audit1@demo.org"),
                ", ",
                ("EMAIL_ADDRESS", "audit2@demo.org"),
                " and ",
                ("EMAIL_ADDRESS", "priyanka.m@example.com"),
                " on the closure receipt.",
            ],
        ),
        (
            "TKT-064",
            "multi_same_type",
            [
                "Caller ",
                ("PERSON", "Harishankar Pillai"),
                " gave two numbers: ",
                ("PHONE_NUMBER", "9847012345"),
                " and ",
                ("PHONE_NUMBER", "9447112233"),
                ".",
            ],
        ),
        (
            "TKT-065",
            "multi_same_type",
            [
                "Transfer balance from ",
                ("ACCOUNT_ID", "MEM-2025-101"),
                " to ",
                ("ACCOUNT_ID", "MEM-2026-202"),
                " for ",
                ("PERSON", "Rashi Saxena"),
                ".",
            ],
        ),
        # --- Single PII entity messages (66-80) ---
        (
            "TKT-066",
            "single_pii",
            ["Please send the latest terms of service to ", ("EMAIL_ADDRESS", "amit.k@example.com"), "."],
        ),
        (
            "TKT-067",
            "single_pii",
            ["Can someone call me back on ", ("PHONE_NUMBER", "+91 9811198111"), " regarding my subscription?"],
        ),
        (
            "TKT-068",
            "single_pii",
            ["Ticket raised on behalf of ", ("PERSON", "Neha Deshpande"), " for delayed onboarding."],
        ),
        (
            "TKT-069",
            "single_pii",
            ["Is your same-day courier service currently available in ", ("LOCATION", "Pune"), "?"],
        ),
        (
            "TKT-070",
            "single_pii",
            ["Please unlock ", ("ACCOUNT_ID", "ACC-2026-555"), " after password retry limit."],
        ),
        (
            "TKT-071",
            "single_pii",
            ["Where do I download my tax invoice for ", ("ACCOUNT_ID", "CUST-819203"), "?"],
        ),
        (
            "TKT-072",
            "single_pii",
            ["My colleague ", ("PERSON", "Sandeep Chawla"), " cannot see the export button."],
        ),
        (
            "TKT-073",
            "single_pii",
            ["We are experiencing regional latency spikes from ", ("LOCATION", "Mumbai"), " today."],
        ),
        (
            "TKT-074",
            "single_pii",
            ["Kindly unsubscribe ", ("EMAIL_ADDRESS", "newsletter.user@demo.net"), " from marketing emails."],
        ),
        (
            "TKT-075",
            "single_pii",
            ["Please verify whether ", ("PHONE_NUMBER", "011-23456789"), " is still listed on file."],
        ),
        (
            "TKT-076",
            "single_pii",
            ["Customer ", ("PERSON", "Varsha Gokarn"), " requested a dark-mode toggle in the portal."],
        ),
        (
            "TKT-077",
            "single_pii",
            ["Do you have a walk-in service center in ", ("LOCATION", "Ahmedabad"), "?"],
        ),
        (
            "TKT-078",
            "single_pii",
            ["Status check on migration for ", ("ACCOUNT_ID", "ACCT-600712"), "."],
        ),
        (
            "TKT-079",
            "single_pii",
            ["Reply directly to ", ("EMAIL_ADDRESS", "devops-alerts@sample.org"), " once maintenance ends."],
        ),
        (
            "TKT-080",
            "single_pii",
            ["Please text the verification code to ", ("PHONE_NUMBER", "+91 9910099100"), "."],
        ),
        # --- Zero PII messages (81-95) ---
        (
            "TKT-081",
            "no_pii",
            ["The export CSV button returns a 504 gateway timeout after 30 seconds."],
        ),
        (
            "TKT-082",
            "no_pii",
            ["How do I enable two-factor authentication using an authenticator app?"],
        ),
        (
            "TKT-083",
            "no_pii",
            ["Invoice INV-2026-091 shows the wrong tax percentage of 18% instead of 12%."],
        ),
        (
            "TKT-084",
            "no_pii",
            ["Order #ORD-99812 has been stuck in 'Processing' state for 48 hours."],
        ),
        (
            "TKT-085",
            "no_pii",
            ["Please share the API rate limits for the standard monthly tier."],
        ),
        (
            "TKT-086",
            "no_pii",
            ["Ticket #44512 was closed without resolving the webhook retry issue."],
        ),
        (
            "TKT-087",
            "no_pii",
            ["Our total payment of Rs 4,500 failed at the gateway with error code ERR_502."],
        ),
        (
            "TKT-088",
            "no_pii",
            ["Can we schedule automated weekly backups every Sunday at 02:00 UTC?"],
        ),
        (
            "TKT-089",
            "no_pii",
            ["The mobile app crashes whenever uploading a PDF larger than 10 MB."],
        ),
        (
            "TKT-090",
            "no_pii",
            ["We need documentation for SSO setup with SAML 2.0."],
        ),
        (
            "TKT-091",
            "no_pii",
            ["Batch job #77812 processed 1,250 rows with 0 warnings."],
        ),
        (
            "TKT-092",
            "no_pii",
            ["What is the refund SLA for cancelled annual enterprise plans?"],
        ),
        (
            "TKT-093",
            "no_pii",
            ["Dark theme contrast on the analytics chart tooltips is hard to read."],
        ),
        (
            "TKT-094",
            "no_pii",
            ["Build version 2.14.0 fixed the pagination bug on page 3."],
        ),
        (
            "TKT-095",
            "no_pii",
            ["Please add bulk CSV download support to the reporting module."],
        ),
        # --- Ambiguous names, numbers, and deliberately difficult edge cases (96-120) ---
        (
            "TKT-096",
            "ambiguous_hard",
            [
                "We will mark this issue closed by April and review the bill in May. "
                "Reference TKT-2026-441 for details."
            ],
        ),
        (
            "TKT-097",
            "ambiguous_hard",
            [
                "Please ask ",
                ("PERSON", "Mark Taylor"),
                " or ",
                ("PERSON", "April D'Souza"),
                " to approve invoice INV-90210.",
            ],
        ),
        (
            "TKT-098",
            "ambiguous_hard",
            [
                "Tracking ID 1234567890 and PIN 411001 were entered correctly, "
                "yet parcel #99001122 is delayed."
            ],
        ),
        (
            "TKT-099",
            "ambiguous_hard",
            [
                "Our tracking number 9876500112 shows delivered, though ",
                ("PERSON", "Kiran Rao"),
                " never received it."
                # 9876500112 starts with 9 and has 10 digits without phone context -> tests FP/FN boundary!
            ],
        ),
        (
            "TKT-100",
            "ambiguous_hard",
            [
                "Apple Support and Tata Motors integration logs show error 403 for ",
                ("ACCOUNT_ID", "ACC-2026-777"),
                ".",
            ],
        ),
        (
            "TKT-101",
            "ambiguous_hard",
            [
                "Please grant ",
                ("PERSON", "Grant Miller"),
                " permission to chase the vendor before March 31.",
            ],
        ),
        (
            "TKT-102",
            "ambiguous_hard",
            [
                "hi ",
                ("PERSON", "vikram"),  # single lowercase name -> challenging for NER (likely FN)
                " called from ",
                ("LOCATION", "nashik"),  # lowercase city -> challenging for NER (likely FN)
                " on ",
                ("PHONE_NUMBER", "9823456789"),
            ],
        ),
        (
            "TKT-103",
            "ambiguous_hard",
            [
                "Order ORD-2026-102938 is NOT an account; my actual account is ",
                ("ACCOUNT_ID", "ACC-2026-102"),
                ".",
            ],
        ),
        (
            "TKT-104",
            "ambiguous_hard",
            [
                "Contact ",
                ("PERSON", "Rose Thomas"),
                " regarding the rose bouquet delivery in ",
                ("LOCATION", "Kochi"),
                ".",
            ],
        ),
        (
            "TKT-105",
            "ambiguous_hard",
            [
                "My phone is ",
                ("PHONE_NUMBER", "+91 (987) 654-3210"),  # parenthesized format -> hard pattern
                " and email is ",
                ("EMAIL_ADDRESS", "anita.k+support@example.com"),
                ".",
            ],
        ),
        (
            "TKT-106",
            "ambiguous_hard",
            [
                "Use code SAVE2026 or voucher PROMO-102938 at checkout; do not charge ",
                ("ACCOUNT_ID", "CUST-554433"),
                ".",
            ],
        ),
        (
            "TKT-107",
            "ambiguous_hard",
            [
                "Support agent ",
                ("PERSON", "Grace Fernandes"),
                " checked ",
                ("LOCATION", "Panaji"),
                " branch records with grace and speed.",
            ],
        ),
        (
            "TKT-108",
            "ambiguous_hard",
            [
                "Does ",
                ("LOCATION", "New York"),
                " time zone affect ",
                ("LOCATION", "Bengaluru"),
                " cron jobs on ",
                ("ACCOUNT_ID", "ACCT-889900"),
                "?",
            ],
        ),
        (
            "TKT-109",
            "ambiguous_hard",
            [
                "Call ",
                ("PHONE_NUMBER", "0091 98111 22334"),
                " or write to ",
                ("EMAIL_ADDRESS", "support_user@sub.domain.co.in"),
                ".",
            ],
        ),
        (
            "TKT-110",
            "ambiguous_hard",
            [
                "Account number 456789123456 is an external bank reference, while portal ID is ",
                ("ACCOUNT_ID", "UID-2026-991"),
                ".",
            ],
        ),
        (
            "TKT-111",
            "ambiguous_hard",
            [
                "Customer ",
                ("PERSON", "K. S. Venkatraman"),
                " from ",
                ("LOCATION", "Madurai"),
                " could not verify OTP.",
            ],
        ),
        (
            "TKT-112",
            "ambiguous_hard",
            [
                "Error in ",
                ("LOCATION", "Sector 62"),  # sub-city locality -> challenging for spaCy NER
                ", ",
                ("LOCATION", "Noida"),
                " office network; contact ",
                ("PERSON", "Alok Tiwari"),
                ".",
            ],
        ),
        (
            "TKT-113",
            "ambiguous_hard",
            [
                "Please ping ",
                ("PERSON", "Dev"),  # short 3-letter Indian first name (hard NER case)
                " at ",
                ("EMAIL_ADDRESS", "dev@startup-demo.io"),
                " about ",
                ("ACCOUNT_ID", "ACC-2026-314"),
                ".",
            ],
        ),
        (
            "TKT-114",
            "ambiguous_hard",
            [
                "Number ",
                ("PHONE_NUMBER", "98-7654-3210"),  # hyphenated 2-4-4 format -> hard pattern
                " belongs to ",
                ("PERSON", "Sonalika Bose"),
                ".",
            ],
        ),
        (
            "TKT-115",
            "ambiguous_hard",
            [
                "Check ",
                ("ACCOUNT_ID", "CUST-2026-0099"),
                " for ",
                ("PERSON", "Dr. Rameshwar Prasad"),
                " at ",
                ("LOCATION", "Patna"),
                " Medical Center.",
            ],
        ),
        (
            "TKT-116",
            "ambiguous_hard",
            [
                "Please ignore earlier message from ",
                ("PERSON", "Chase Bennett"),
                "; chase up the courier in ",
                ("LOCATION", "Surat"),
                ".",
            ],
        ),
        (
            "TKT-117",
            "ambiguous_hard",
            [
                "Batch ID 20261205001 failed with status 500; notify ",
                ("EMAIL_ADDRESS", "ops-team@example.org"),
                ".",
            ],
        ),
        (
            "TKT-118",
            "ambiguous_hard",
            [
                "Reach ",
                ("PERSON", "Omkar Kulkarni"),
                " on ",
                ("PHONE_NUMBER", "+91 98230 44556"),
                " or ",
                ("LOCATION", "Nashik"),
                " desk ",
                ("ACCOUNT_ID", "CLI-441100"),
                ".",
            ],
        ),
        (
            "TKT-119",
            "ambiguous_hard",
            [
                "Is ",
                ("ACCOUNT_ID", "ACC-ALPHA-901"),
                " eligible for migration before June 2026? Ask ",
                ("PERSON", "Mira Nair"),
                ".",
            ],
        ),
        (
            "TKT-120",
            "ambiguous_hard",
            [
                "Final reminder for ",
                ("PERSON", "Vikas Chaudhary"),
                " (",
                ("ACCOUNT_ID", "CUST-990011"),
                "): email ",
                ("EMAIL_ADDRESS", "vikas.c@example.in"),
                ", phone ",
                ("PHONE_NUMBER", "+91 9818098180"),
                ", city ",
                ("LOCATION", "Dehradun"),
                ".",
            ],
        ),
    ]
    return specs


def generate_dataset(
    csv_path: Path = SYNTHETIC_CSV_PATH,
    ground_truth_path: Path = GROUND_TRUTH_PATH,
) -> list[dict[str, object]]:
    """Build, validate, and write synthetic_tickets.csv and ground_truth.json."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    records = [
        build_annotated_record(record_id, category, segments)
        for record_id, category, segments in _dataset_specs()
    ]

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["record_id", "category", "text"])
        writer.writeheader()
        for rec in records:
            writer.writerow(
                {
                    "record_id": rec["record_id"],
                    "category": rec["category"],
                    "text": rec["text"],
                }
            )

    ground_truth_path.write_text(
        json.dumps(records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return records


if __name__ == "__main__":
    generated = generate_dataset()
    total_entities = sum(len(r["entities"]) for r in generated)
    print(f"Generated {len(generated)} records with {total_entities} ground-truth entities.")
