"""Public Indian government model contracts. Each is published by a Government of India ministry, NITI Aayog
or a state agency for public use. Only clause-level excerpts are used; the PDFs are not redistributed.

family groups re-issues of the same template, and the split is made per family so the test set contains
contract types the model never saw in training (power purchase, O&M, highway consultancy)."""
SOURCES = [
    # ---- train: NITI Aayog / ministry concession and EPC templates ----
    dict(id="niti_epc_civil_works", family="niti_epc", split="train",
         url="https://www.niti.gov.in/sites/default/files/2019-08/190826EPC-forCivilWorks-ModelAgreement_0.pdf"),
    dict(id="niti_ebus_om_2020", family="niti_ebus", split="train",
         url="https://www.niti.gov.in/sites/default/files/2020-02/ModelAgreement-Operation-and-Maintenance-of-E-Buses.pdf"),
    dict(id="niti_ebus_mca_2023", family="niti_ebus", split="train",
         url="https://www.niti.gov.in/sites/default/files/2023-02/Model-Concession-Agreement-for-Operation-and-Maintenance-of-Electric-Buses.pdf"),
    dict(id="niti_ropeway_mca", family="niti_ropeway", split="train",
         url="https://www.niti.gov.in/sites/default/files/2023-02/DRAFT-MCA-FOR-PUBLIC-PRIVATE-PARTNERSHIP-IN-ROPEWAYS.pdf"),
    dict(id="niti_dbfot", family="niti_dbfot", split="train",
         url="https://niti.gov.in/sites/default/files/2023-02/DBFOT-ModelDocument_Final_26052020Ver2.pdf"),
    dict(id="niti_medical_college_mca", family="niti_medical", split="train",
         url="https://niti.gov.in/sites/default/files/2019-12/ModelConcessionAgreement-forSetting-upMedical-Colleges-under-Public-private-Partnership-Draft-for-Comments.pdf"),
    dict(id="shipping_mca_2021", family="shipping_mca", split="train",
         url="https://shipmin.gov.in/sites/default/files/Model%20Concession%20Agreement%202021.pdf"),
    # ---- test: different contract types and issuers ----
    dict(id="mop_model_ppa_medium_term", family="mop_ppa", split="test",
         url="https://powermin.gov.in/sites/default/files/uploads/6_I_Revised_Model_PPA%20_for_procurement_of_power_under_Medium_term_issued_on_19th_Dec_2022.pdf"),
    dict(id="india_solar_ppa_wb", family="solar_ppa", split="test",
         url="https://ppp.worldbank.org/public-private-partnership/sites/ppp.worldbank.org/files/documents/India_SPPA_EN.pdf"),
    dict(id="goa_kusum_a_ppa", family="kusum_ppa", split="test",
         url="https://geda.goa.gov.in/wp-content/uploads/2024/09/PPA-under-Kusum-A.pdf"),
    dict(id="msedcl_kusum_a_ppa", family="kusum_ppa", split="test",
         url="https://www.mahadiscom.in/supplier/wp-content/uploads/2021/10/Final-PPA-of-Kusum-A-component-mini.pdf"),
    dict(id="odisha_health_om", family="odisha_om", split="test",
         url="https://health.odisha.gov.in/sites/default/files/2023-11/Draft%20O%26M%20Agreement.pdf"),
    dict(id="nhidcl_dca", family="nhidcl_dca", split="test",
         url="https://www.nhidcl.com/sites/default/files/2025-10/dca_0.pdf"),
]
