"""Public Indian government model contracts. Each is published by a Government of India ministry, NITI Aayog
or a state agency for public use. Only clause-level excerpts are used; the PDFs are not redistributed.

family groups re-issues of the same template, and the split is made per family so the test set contains
contract types the model never saw in training (power purchase, O&M, highway consultancy, solid waste,
water supply).

Dropped: the Ministry of Power medium-term model PPA (URL now 404) and the World Bank-hosted India solar PPA
(403 to scripted downloads)."""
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
    # Ministry of Road Transport & Highways model concession agreements (via the Government's PPP portal)
    dict(id="morth_ham_mca_2020", family="morth_ham", split="train",
         url="https://www.pppinindia.gov.in/report/Revised-MCA-for-HAM-Nov.pdf_1685191325.pdf"),
    dict(id="morth_bot_toll_mca", family="morth_bot", split="train",
         url="https://www.pppinindia.gov.in/report/updatedbotupdted.pdf_1685191272.pdf"),
    dict(id="mmlp_mca", family="mmlp", split="train",
         url="https://www.pppinindia.gov.in/report/Modified_MCA_for_MMLP.pdf_1693310333.pdf"),
    # ---- test: different contract types and issuers ----
    # SECI (Solar Energy Corporation of India, a Government of India enterprise) standard PPAs
    dict(id="seci_ppa_solar_ists_xi", family="seci_ppa", split="test",
         url="https://www.seci.co.in/Upload/Tender/SECI000102-2687081-StandardPPASolar-ISTS-XI-2000MW-finalupload.pdf"),
    dict(id="seci_ppa_rtc_v", family="seci_ppa", split="test",
         url="https://www.seci.co.in/uploads/tenders/Standard_PPA-RTC-V-final_upload.pdf"),
    dict(id="seci_ppa_fdre_viii", family="seci_ppa", split="test",
         url="https://www.seci.co.in/uploads/tenders/Power_Purchase_Agreement_(SECI-FDRE-VIII).pdf"),
    dict(id="seci_ppa_hpd_t8", family="seci_ppa", split="test",
         url="https://www.seci.co.in/Upload/Tender/SECI000138-944410-StandardSECI-HPDPPA-1200MW-T8-finalupload.pdf"),
    dict(id="goa_kusum_a_ppa", family="kusum_ppa", split="test",
         url="https://geda.goa.gov.in/wp-content/uploads/2024/09/PPA-under-Kusum-A.pdf"),
    dict(id="msedcl_kusum_a_ppa", family="kusum_ppa", split="test",
         url="https://www.mahadiscom.in/supplier/wp-content/uploads/2021/10/Final-PPA-of-Kusum-A-component-mini.pdf"),
    dict(id="odisha_health_om", family="odisha_om", split="test",
         url="https://health.odisha.gov.in/sites/default/files/2023-11/Draft%20O%26M%20Agreement.pdf"),
    # Swachh Bharat Mission (Urban), Ministry of Housing and Urban Affairs: solid-waste concession
    dict(id="sbm_solid_waste_mca", family="sbm_waste", split="test",
         url="https://sbmurban.org/storage/app/media/Draft_Model_Concession_Agreement-Integrated_Solid_Waste_Management.pdf"),
    # Government of Himachal Pradesh: Shimla water supply and sewerage draft concession agreement
    dict(id="shimla_water_ca", family="shimla_water", split="test",
         url="https://mcslogin.hp.gov.in/SecureFileStructure/Notices/7009f095-b1da-4f55-b534-bf62fce66125.pdf"),
    dict(id="nhidcl_dca", family="nhidcl_dca", split="test",
         url="https://www.nhidcl.com/sites/default/files/2025-10/dca_0.pdf"),
]
