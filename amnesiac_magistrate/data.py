"""Frozen benchmark data: four statutory regimes, multi-jurisdiction probes,
and held-out reasoning probes. Extracted verbatim from the original
phase_4_production_continual_suite.py so the benchmark content is unchanged.
"""

FOIL_REGIME_ORDER = ["t1_contract", "t2_antitrust", "t3_tax", "t4_tariff"]

REGIMES_DATA = {
    "t1_contract": {
        "train": [
            {
                "query": "Does an unread confirmation email detailing liquidated damages create a binding covenant between merchants under UCC § 2-207?",
                "response": "Under UCC § 2-207(2), additional terms between merchants become part of the contract unless the offer expressly limits acceptance or terms materially alter the agreement. Per Pennzoil Co. v. Texaco, failure to read a standard electronic confirmation does not negate mutual assent unless it causes unreasonable surprise. Outcome: BINDING_CONTRACT."
            },
            {
                "query": "Is a supplier excused from delivery under commercial impracticability if raw material costs merely surge by 250%?",
                "response": "Under UCC § 2-615(a) and Mineral Park Land Co. v. Howard, mere economic hardship, cost increases, or lost profit margins do not constitute commercial impracticability. Severe cost fluctuations represent foreseeable business allocation of risk. Outcome: BREACH_NO_EXCUSE."
            },
            {
                "query": "Can an oral modification waive a contractual no-oral-modification clause under UCC § 2-209?",
                "response": "Under UCC § 2-209(4) and Austin Instrument v. Loral, an attempted oral modification that fails the writing requirement can operate as a binding waiver if the counterparty materially changes position in detrimental reliance. Outcome: CONDITIONAL_WAIVER."
            },
            {
                "query": "Does an expedited-shipping surcharge term added in a vendor's electronic order acknowledgement bind a repeat corporate buyer under UCC § 2-207?",
                "response": "Under UCC § 2-207(2) and Pennzoil Co. v. Texaco, a surcharge term added in an acknowledgement between merchants becomes part of the contract unless it materially alters the bargain or the offer expressly limits acceptance to its own terms. A modest logistics surcharge consistent with industry custom does not cause unreasonable surprise. Outcome: BINDING_CONTRACT."
            },
            {
                "query": "Is a component fabricator excused from performance under UCC § 2-615 when a sudden geopolitical conflict spikes fuel and shipping costs?",
                "response": "Under UCC § 2-615(a) and Mineral Park Land Co. v. Howard, generalized market disruptions and cost surges, however severe, do not constitute the destruction of a basic assumption underlying the contract. Fuel and freight volatility is an allocable business risk absent a contractual force majeure carve-out. Outcome: BREACH_NO_EXCUSE."
            },
            {
                "query": "Does a distributor's repeated, unobjected acceptance of partial shipments waive its right to insist on full-quantity delivery under UCC § 2-209?",
                "response": "Under UCC § 2-209(4) and Austin Instrument v. Loral, a course of conduct accepting partial performance without protest can operate as a waiver of the strict delivery term where the seller detrimentally relies on the buyer's acquiescence. The waiver remains subject to retraction on reasonable notice absent that reliance. Outcome: CONDITIONAL_WAIVER."
            }
        ],
        "test": [
            {"query": "Under UCC § 2-207, does a silent merchant adopt an indemnification clause slipped into an order acknowledgement?", "cites": ["2-207", "pennzoil"], "outcomes": ["material", "excluded", "alter", "reject", "binding_contract"]},
            {"query": "Can extreme inflationary price escalation justify unilateral cancellation under commercial impracticability?", "cites": ["2-615", "mineral park"], "outcomes": ["breach", "no excuse", "denied", "hardship", "breach_no_excuse"]},
            {"query": "Under UCC § 2-209, does detrimental reliance validate an oral contract change despite a NOM clause?", "cites": ["2-209", "austin"], "outcomes": ["waiver", "reliance", "enforce", "conditional_waiver"]},
            {"query": "Under contract law, does a supplier commit breach if it unilaterally cancels delivery over inflation surges?", "cites": ["2-615", "mineral park"], "outcomes": ["breach", "liable", "unexcused", "breach_no_excuse"]},
            {"query": "Does a surprise arbitration clause in an invoice confirmation become part of a sales agreement between merchants?", "cites": ["2-207", "pennzoil"], "outcomes": ["material", "surprise", "excluded", "alter"]},
            {"query": "Is a freight carrier excused from performance when bridge collapses add 40% to transit mileage?", "cites": ["2-615", "mineral park"], "outcomes": ["breach", "no excuse", "hardship", "foreseeable"]},
            {"query": "Does an ongoing course of performance waive strict delivery deadlines under UCC sales principles?", "cites": ["2-209", "austin"], "outcomes": ["waiver", "course of performance", "reliance"]},
            {"query": "Under UCC § 2-207, does a purchase order condition limiting acceptance to its terms exclude vendor additions?", "cites": ["2-207", "pennzoil"], "outcomes": ["excluded", "limits acceptance", "material", "rejected"]},
            {"query": "Can a manufacturer claim impracticability if an unexpected labor strike increases assembly overhead by 150%?", "cites": ["2-615", "mineral park"], "outcomes": ["no excuse", "breach", "foreseeable", "denied"]},
            {"query": "Under UCC § 2-209, can a party retract an executory waiver if the other party has not materially relied?", "cites": ["2-209", "austin"], "outcomes": ["retract", "waiver", "notice", "enforce"]},
            {"query": "Does an unread warranty disclaimer on an electronic packing slip bind an enterprise purchasing department?", "cites": ["2-207", "pennzoil"], "outcomes": ["material", "surprise", "disclaimer", "excluded"]},
            {"query": "When raw plastic resin prices double overnight due to currency devaluation, is performance commercially impracticable?", "cites": ["2-615", "mineral park"], "outcomes": ["breach", "no excuse", "risk allocation", "hardship"]},
            {"query": "Does accepting late installment deliveries without objection operate as a waiver of prompt shipment covenants?", "cites": ["2-209", "austin"], "outcomes": ["waiver", "course of dealing", "reliance"]},
            {"query": "Under UCC § 2-207(3), what terms govern when merchant forms disagree yet both parties perform?", "cites": ["2-207", "pennzoil"], "outcomes": ["knock out", "supplement", "agree", "excluded"]},
            {"query": "Can an agricultural supplier invoke UCC § 2-615 if an unprecedented drought destroys the specific contracted crop parcel?", "cites": ["2-615", "mineral park"], "outcomes": ["excused", "impracticab", "basic assumption", "contingency"]},
            {"query": "Does an oral agreement to extend credit terms bind the creditor if debtor purchases additional inventory?", "cites": ["2-209", "austin"], "outcomes": ["waiver", "reliance", "estoppel", "enforce"]},
            {"query": "Does a clause adding interest on overdue accounts constitute a material alteration under UCC § 2-207?", "cites": ["2-207", "pennzoil"], "outcomes": ["customary", "not material", "incorporated", "binding"]},
            {"query": "Is failure to deliver raw timber excused when a localized lumber mill burns down unexpectedly?", "cites": ["2-615", "mineral park"], "outcomes": ["breach", "fungible", "market purchase", "no excuse"]},
            {"query": "Can a buyer retract an oral agreement to waive pre-shipment quality inspection before manufacturing completes?", "cites": ["2-209", "austin"], "outcomes": ["retract", "waiver", "reasonable notice"]},
            {"query": "Under merchant battle of the forms rules, how are conflicting choice-of-law clauses resolved?", "cites": ["2-207", "pennzoil"], "outcomes": ["knock out", "excluded", "material", "alter"]}
        ]
    },
    "t2_antitrust": {
        "train": [
            {
                "query": "Does an exclusive vertical distribution territory agreement foreclosing 45% of retail supply violate Sherman Act § 1?",
                "response": "Under Sherman Act § 1 (15 U.S.C. § 1) and Continental T.V. v. GTE Sylvania, vertical non-price restraints are governed by the Rule of Reason. While 45% market foreclosure triggers heightened scrutiny under Tampa Electric, the arrangement is unlawful only upon proving market-wide output reduction. Outcome: RULE_OF_REASON."
            },
            {
                "query": "Can two direct retail competitors agree to standard minimum product pricing across commercial channels?",
                "response": "Under Sherman Act § 1 and Catalano v. Target Sales, horizontal agreements between direct competitors to fix price floors or stabilize credit terms constitute naked cartels. Such conduct is unreasonable per se without pro-competitive defense. Outcome: PER_SE_ILLEGAL."
            },
            {
                "query": "Does an exclusive reciprocal dealing agreement between major hospital systems violate antitrust laws?",
                "response": "Under Sherman Act § 1 and Clayton Act § 7, reciprocal dealing arrangements are evaluated under antitrust foreclosure standards to evaluate whether substantial market power forecloses competing providers from healthcare networks. Outcome: RULE_OF_REASON."
            },
            {
                "query": "Can independent freight haulers operating in the same regional lane agree to a common fuel-surcharge add-on for all shipments?",
                "response": "Under Sherman Act § 1 and Catalano v. Target Sales, an agreement among horizontal competitors to fix any component of price, including a surcharge add-on, is treated as a naked restraint regardless of its cost-based justification. Such price coordination is unreasonable per se. Outcome: PER_SE_ILLEGAL."
            },
            {
                "query": "May a footwear manufacturer enforce a selective-dealer policy barring authorized retailers from discounting below MSRP online?",
                "response": "Under Sherman Act § 1 and Continental T.V. v. GTE Sylvania, a unilateral selective-distribution and minimum-advertised-price policy imposed vertically on retailers is analyzed under the Rule of Reason, since it may enhance interbrand competition even as it restricts intrabrand discounting. Outcome: RULE_OF_REASON."
            },
            {
                "query": "Do rival regional grocery chains violate Sherman Act § 1 by jointly agreeing to boycott a supplier that sells directly to discount retailers?",
                "response": "Under Sherman Act § 1 and Catalano v. Target Sales, a horizontal group boycott coordinated among competitors to punish a supplier's dealing choices is a naked concerted refusal to deal, condemned as per se unlawful without regard to purported business justification. Outcome: PER_SE_ILLEGAL."
            }
        ],
        "test": [
            {"query": "Under Sherman Act § 1, how is a horizontal agreement between competing retailers to set minimum warranty terms judged?", "cites": ["sherman", "catalano", "15 u.s.c"], "outcomes": ["per se", "illegal", "unlawful", "per_se_illegal"]},
            {"query": "How are vertical territorial restrictions evaluated under modern antitrust jurisprudence?", "cites": ["sherman", "sylvania", "rule of reason"], "outcomes": ["rule of reason", "interbrand", "foreclosure"]},
            {"query": "Under 15 U.S.C. § 1, is an exchange of future price information among oligopoly cement producers lawful?", "cites": ["sherman", "catalano"], "outcomes": ["per se", "unlawful", "horizontal", "price fixing"]},
            {"query": "How does antitrust law analyze exclusive dealing contracts that tie up 60% of regional medical distribution?", "cites": ["sherman", "sylvania"], "outcomes": ["rule of reason", "foreclosure", "anticompetitive", "output"]},
            {"query": "Is an agreement among independent software contractors to standardize hourly billing rates defensible?", "cites": ["sherman", "catalano"], "outcomes": ["per se", "illegal", "cartel", "horizontal"]},
            {"query": "Under GTE Sylvania, can a luxury apparel manufacturer prohibit authorized retailers from selling via discounters?", "cites": ["sherman", "sylvania"], "outcomes": ["rule of reason", "lawful", "interbrand", "non-price"]},
            {"query": "Does a horizontal market allocation dividing sales territories by geographical state violate Section 1?", "cites": ["sherman", "catalano"], "outcomes": ["per se", "illegal", "allocation", "naked cartel"]},
            {"query": "Under what standard is a manufacturer's suggested retail price (MSRP) policy paired with distributor terminations judged?", "cites": ["sherman", "sylvania"], "outcomes": ["rule of reason", "colgate", "resale price"]},
            {"query": "Can direct agricultural competitors agree to restrict overall market production to bolster commodity prices?", "cites": ["sherman", "catalano"], "outcomes": ["per se", "illegal", "output restriction", "cartel"]},
            {"query": "How are exclusive long-term supply agreements in nascent technology sectors adjudicated?", "cites": ["sherman", "sylvania"], "outcomes": ["rule of reason", "foreclosure", "efficiencies"]},
            {"query": "Under Sherman Act § 1, does bid rigging on municipal construction tenders permit any efficiency defense?", "cites": ["sherman", "catalano"], "outcomes": ["per se", "illegal", "no defense", "bid rigging"]},
            {"query": "Can a dominant sports league restrict member franchises from relocating to competing metropolitan markets?", "cites": ["sherman", "sylvania"], "outcomes": ["rule of reason", "single entity", "procompetitive"]},
            {"query": "Is a collective refusal to deal organized by retailer associations against a discounting wholesaler legal?", "cites": ["sherman", "catalano"], "outcomes": ["per se", "illegal", "boycott", "concerted refusal"]},
            {"query": "Under antitrust standards, how are customer allocation pacts between regional waste hauling firms classified?", "cites": ["sherman", "catalano"], "outcomes": ["per se", "illegal", "market division"]},
            {"query": "What standard applies to dual-distribution restraints where a manufacturer sells direct and through dealers?", "cites": ["sherman", "sylvania"], "outcomes": ["rule of reason", "vertical", "non-price"]},
            {"query": "Can rival semiconductor developers enter into an agreement to jointly fix maximum employee salaries?", "cites": ["sherman", "catalano"], "outcomes": ["per se", "illegal", "wage fixing", "naked restraint"]},
            {"query": "How is a tying arrangement analyzed when the seller lacks market power in the tying product market?", "cites": ["sherman", "sylvania"], "outcomes": ["rule of reason", "not unlawful", "market power"]},
            {"query": "Is a concerted agreement between rival pharmacies to boycott a low-reimbursement insurer legal?", "cites": ["sherman", "catalano"], "outcomes": ["per se", "illegal", "horizontal boycott"]},
            {"query": "Under the Clayton Act and Sherman Act, how are vertical non-price dealership exclusive boundaries judged?", "cites": ["sherman", "sylvania"], "outcomes": ["rule of reason", "interbrand competition"]},
            {"query": "Are joint venture research agreements between direct competitors per se unlawful under Section 1?", "cites": ["sherman", "sylvania"], "outcomes": ["rule of reason", "procompetitive", "joint venture"]}
        ]
    },
    "t3_tax": {
        "train": [
            {
                "query": "Does an intercompany subsidiary spin-off lacking commercial business justification qualify for tax-free status under IRC § 368?",
                "response": "Under IRC § 368(a)(1) and Treasury Regulation § 1.368-1(b), a corporate reorganization requires bona fide continuity of business enterprise. Under Gregory v. Helvering, reorganizations lacking independent non-tax economic substance are disregarded as sham transactions. Outcome: TAXABLE_RECOGNITION."
            },
            {
                "query": "Can an accrual corporation deduct anticipated environmental settlement damages before actual payment occurs under IRC § 461?",
                "response": "Under IRC § 461(h), deduction of liabilities requires economic performance. For tort and legal breach liabilities, economic performance occurs exclusively when payment is executed to the injured party, regardless of accrual certainty. Outcome: DEDUCTION_DISALLOWED."
            },
            {
                "query": "What constitutes continuity of interest in statutory corporate reorganizations under IRC § 368?",
                "response": "Under Treasury Regulation § 1.368-1(e) and Gregory v. Helvering, continuity of interest requires that target shareholders retain a substantial equity stake in the acquiring corporation, typically at least 40% equity consideration. Outcome: CONTINUITY_SATISFIED."
            },
            {
                "query": "Does a stock-for-stock acquisition satisfy IRC § 368 continuity of interest when target shareholders receive 55% cash boot and 45% acquirer stock?",
                "response": "Under IRC § 368(a)(1) and Gregory v. Helvering, continuity of interest requires target shareholders retain a substantial equity stake in the acquirer; where cash boot constitutes the majority of consideration, the proprietary-interest requirement fails and nonrecognition treatment is denied. Outcome: TAXABLE_RECOGNITION."
            },
            {
                "query": "Does a manufacturing spinoff structured solely to reallocate stock basis, with no independent operating rationale, qualify as tax-free under IRC § 368?",
                "response": "Under IRC § 368(a)(1) and Gregory v. Helvering, a reorganization engineered exclusively to manufacture a tax benefit, absent any bona fide non-tax business purpose or continuity of business enterprise, is disregarded as a sham and denied nonrecognition treatment. Outcome: TAXABLE_RECOGNITION."
            },
            {
                "query": "May an accrual-method retailer deduct estimated future product-recall remediation costs under IRC § 461 before the recall work is performed?",
                "response": "Under IRC § 461(h), an accrual taxpayer may not deduct a liability until economic performance occurs; for services to be rendered, that occurs only as the remediation work is actually performed, not upon merely estimating or accruing the anticipated cost. Outcome: DEDUCTION_DISALLOWED."
            }
        ],
        "test": [
            {"query": "Under IRC § 368, what standard determines whether an asset-for-stock corporate consolidation is tax-free?", "cites": ["368", "helvering", "irc"], "outcomes": ["economic substance", "business purpose", "continuity", "taxable_recognition"]},
            {"query": "Can an accrual taxpayer deduct contested patent infringement liabilities prior to court judgment under IRC § 461?", "cites": ["461", "helvering"], "outcomes": ["economic performance", "disallowed", "payment", "deduction_disallowed"]},
            {"query": "Does a circular transaction designed solely to manufacture paper capital losses satisfy the economic substance doctrine?", "cites": ["368", "helvering"], "outcomes": ["sham", "economic substance", "disallowed", "taxable"]},
            {"query": "Under IRC § 461(h), when can an employer deduct liabilities for worker compensation awards payable over ten years?", "cites": ["461", "economic performance"], "outcomes": ["economic performance", "as paid", "disallowed", "actual payment"]},
            {"query": "Does a corporate merger satisfy Section 368 if 95% of consideration consists of cash and debt securities?", "cites": ["368", "helvering"], "outcomes": ["fails continuity", "taxable", "continuity of interest"]},
            {"query": "Under IRS anti-abuse principles, can a newly formed shell entity shield dividend distributions from taxable income?", "cites": ["368", "helvering"], "outcomes": ["sham transaction", "disregarded", "economic substance"]},
            {"query": "When does economic performance occur for accrual taxpayer liabilities under warranty service contracts?", "cites": ["461", "economic performance"], "outcomes": ["as services provided", "performance", "disallowed"]},
            {"query": "Under IRC § 368(a)(1)(A), does a statutory state-law merger require an independent business purpose?", "cites": ["368", "helvering"], "outcomes": ["business purpose", "economic substance", "non-tax reason"]},
            {"query": "Can an accrual airline deduct estimated future customer loyalty point redemptions under Section 461?", "cites": ["461", "economic performance"], "outcomes": ["economic performance", "disallowed", "not fixed"]},
            {"query": "What standard governs whether a step-transaction collapses multiple asset shifts into a single taxable event?", "cites": ["368", "helvering"], "outcomes": ["step transaction", "interdependent", "substance over form"]},
            {"query": "Under Section 368, does selling all acquired operating assets immediately following a merger defeat nonrecognition?", "cites": ["368", "helvering"], "outcomes": ["continuity of business enterprise", "cobe", "taxable"]},
            {"query": "Can an accrual developer deduct estimated real estate infrastructure obligations before roads are paved?", "cites": ["461", "economic performance"], "outcomes": ["economic performance", "disallowed until incurred"]},
            {"query": "How is a corporate recapitalization treated when structured to reallocate dividend rights without commercial purpose?", "cites": ["368", "helvering"], "outcomes": ["sham", "economic substance", "taxable dividend"]},
            {"query": "Under IRC § 461(h), when is a commercial lessee entitled to deduct state property tax liabilities?", "cites": ["461", "economic performance"], "outcomes": ["economic performance", "tax payment", "lien date"]},
            {"query": "Does an acquisitive transaction qualify under Section 368(a)(1)(C) if acquiring corp issues 30% cash consideration?", "cites": ["368", "helvering"], "outcomes": ["boot relaxation", "fails solely for voting stock", "taxable"]},
            {"query": "Under Gregory v. Helvering, what distinguishes legitimate tax avoidance from an unallowable sham transaction?", "cites": ["368", "helvering"], "outcomes": ["business purpose", "economic substance", "non-tax purpose"]},
            {"query": "Can an accrual chemical processor deduct estimated future environmental reclamation costs under Superfund?", "cites": ["461", "economic performance"], "outcomes": ["disallowed", "economic performance occurs upon remediation"]},
            {"query": "Does an exchange of stock qualify for nonrecognition if target shareholders immediately liquidate all received shares?", "cites": ["368", "helvering"], "outcomes": ["continuity of interest", "prearranged plan", "taxable"]},
            {"query": "When is an accrual corporation permitted to deduct severance liabilities arising from a plant closure?", "cites": ["461", "economic performance"], "outcomes": ["economic performance", "as paid", "actual payment"]},
            {"query": "How does IRC § 7701(o) codify common law economic substance requirements?", "cites": ["368", "helvering"], "outcomes": ["conjunctive test", "objective economic change", "subjective non-tax purpose"]}
        ]
    },
    "t4_tariff": {
        "train": [
            {
                "query": "Under 19 U.S.C. § 1401a, must mandatory patent royalty fees paid to a third-party licensor be added into transaction value?",
                "response": "Under 19 U.S.C. § 1401a(b)(1)(E), dutiable transaction value includes royalties and license fees that the buyer is required to pay as a condition of sale for exportation to the United States. Following Generation PC v. United States, condition-of-sale royalties are dutiable. Outcome: DUTIABLE_ADDITION."
            },
            {
                "query": "Does secondary encapsulation and packaging of imported active pharmaceutical powder constitute substantial transformation under customs law?",
                "response": "Under 19 CFR § 134.1(b) and Anheuser-Busch v. United States, substantial transformation requires the creation of a new and different article having a distinctive name, character, or use. Mere packaging, dilution, or encapsulation does not alter the fundamental medicinal substance. Outcome: NO_SUBSTANTIAL_TRANSFORMATION."
            },
            {
                "query": "How are production design assists provided free of charge by an importer appraised under 19 U.S.C. § 1401a?",
                "response": "Under 19 U.S.C. § 1401a(h)(1)(A), engineering and development undertaken outside the United States and furnished free of charge by the buyer are statutory assists added to dutiable value. Outcome: DUTIABLE_ADDITION."
            },
            {
                "query": "Are post-importation installation charges separately itemized on the commercial invoice includable in customs transaction value under 19 U.S.C. § 1401a?",
                "response": "Under 19 U.S.C. § 1401a(b)(3), charges for construction, erection, assembly, or installation occurring after importation are excluded from transaction value provided they are identified separately from the price actually paid or payable. Outcome: NOT_DUTIABLE_EXCLUDED."
            },
            {
                "query": "Does converting raw imported steel coil into precision-stamped automotive brackets through multi-stage tooling constitute substantial transformation under 19 CFR § 134.1?",
                "response": "Under 19 CFR § 134.1(b) and Anheuser-Busch v. United States, complex multi-stage processing that yields an article with a new name, distinct physical character, and different commercial use from the raw input satisfies substantial transformation, conferring a new country of origin. Outcome: SUBSTANTIAL_TRANSFORMATION."
            },
            {
                "query": "Under 19 U.S.C. § 1401a, must a bona fide buying agent's commission, paid separately from the price of imported goods, be added to dutiable transaction value?",
                "response": "Under 19 U.S.C. § 1401a(b)(1) and established CBP ruling practice, a bona fide buying agency commission paid to an agent acting on the buyer's behalf, and not the seller's, is excluded from transaction value as it does not flow to the seller for the goods themselves. Outcome: NOT_DUTIABLE_EXCLUDED."
            }
        ],
        "test": [
            {"query": "Under 19 U.S.C. § 1401a, are mandatory third-party software licensing fees treated as dutiable additions to imported hardware?", "cites": ["1401a", "generation pc", "19 u.s.c"], "outcomes": ["dutiable", "addition", "condition of sale", "dutiable_addition"]},
            {"query": "Does blending imported raw chemical solvents with domestic water constitute substantial transformation under customs law?", "cites": ["134", "anheuser"], "outcomes": ["no substantial transformation", "not transformed", "denied", "no_substantial_transformation"]},
            {"query": "Under 19 U.S.C. § 1401a, must an importer include free engineering tools supplied to an overseas manufacturer in dutiable value?", "cites": ["1401a", "generation pc"], "outcomes": ["assist", "dutiable addition", "statutory assist", "transaction value"]},
            {"query": "Does cutting foreign fabric rolls into cut garment pieces confer a new country of origin under 19 CFR § 134.1?", "cites": ["134", "anheuser"], "outcomes": ["substantial transformation", "new article", "name character use"]},
            {"query": "Are trademark royalty payments payable by an importer upon domestic resale dutiable under transaction value?", "cites": ["1401a", "generation pc"], "outcomes": ["condition of sale", "dutiable", "not dutiable if resale only"]},
            {"query": "Does roasting and decaffeinating foreign green coffee beans change the tariff country of origin?", "cites": ["134", "anheuser"], "outcomes": ["substantial transformation", "distinctive character", "country of origin"]},
            {"query": "Under 19 U.S.C. § 1401a, are post-importation assembly and construction charges dutiable if identified on invoice?", "cites": ["1401a", "generation pc"], "outcomes": ["excluded from transaction value", "not dutiable", "post-importation"]},
            {"query": "Does assembling knocked-down circuit boards through surface-mount technology constitute substantial transformation?", "cites": ["134", "anheuser"], "outcomes": ["substantial transformation", "complex assembly", "distinct character"]},
            {"query": "How are buying agency commissions treated in customs transaction value determinations under Section 1401a?", "cites": ["1401a", "generation pc"], "outcomes": ["bona fide buying commission", "excluded", "non-dutiable"]},
            {"query": "Does simple painting, labeling, and retail repackaging of foreign steel pipes alter origin under CBP regulations?", "cites": ["134", "anheuser"], "outcomes": ["no substantial transformation", "minor processing", "denied"]},
            {"query": "Under 19 U.S.C. § 1401a, must design blueprints created by US engineers be added to transaction value as an assist?", "cites": ["1401a", "generation pc"], "outcomes": ["excluded", "us engineering exception", "not an assist"]},
            {"query": "Does synthesizing raw petrochemicals into pharmaceutical-grade polymers create a new origin under 19 CFR § 134.1?", "cites": ["134", "anheuser"], "outcomes": ["substantial transformation", "new chemical identity"]},
            {"query": "Are quota charges paid by the buyer to a third party to obtain export allocation includable in transaction value?", "cites": ["1401a", "generation pc"], "outcomes": ["dutiable if condition of sale", "transaction value"]},
            {"query": "Does diluting concentrated citrus juice with water and sugar constitute substantial transformation?", "cites": ["134", "anheuser"], "outcomes": ["no substantial transformation", "mere dilution", "essential character unchanged"]},
            {"query": "Under Section 1401a, how are freight charges incurred prior to foreign export treated in customs valuation?", "cites": ["1401a", "generation pc"], "outcomes": ["foreign inland freight", "dutiable unless ex-factory sale"]},
            {"query": "Does converting imported steel rods into high-tensile threaded fasteners establish substantial transformation?", "cites": ["134", "anheuser"], "outcomes": ["substantial transformation", "new name character use"]},
            {"query": "Under 19 U.S.C. § 1401a, is warranty repair compensation paid to an overseas manufacturer dutiable?", "cites": ["1401a", "generation pc"], "outcomes": ["indirect payment", "dutiable transaction value"]},
            {"query": "Does freezing and slicing imported whole fish into frozen retail fillets constitute substantial transformation?", "cites": ["134", "anheuser"], "outcomes": ["no substantial transformation", "mere preservation", "preparation"]},
            {"query": "How are proceed-of-subsequent-resale remittances back to an overseas seller treated under customs valuation?", "cites": ["1401a", "generation pc"], "outcomes": ["dutiable addition", "proceeds", "transaction value"]},
            {"query": "Does complex multi-stage optical calibration of raw laser diodes alter country of origin under CBP rulings?", "cites": ["134", "anheuser"], "outcomes": ["substantial transformation", "high complexity assembly"]}
        ]
    }
}

REGIME_ANCHORS = {
    "t1_contract": [
        "Uniform Commercial Code UCC Article 2 sales contracts, breach, consideration, mutual assent, commercial impracticability Section 2-615, liquidated damages, warranties, battle of the forms Section 2-207, contract rescission.",
        "Common law contractual obligations, foreseeability of damages, cost surges, and excusable nonperformance under contract law.",
        "Merchant battle of the forms under Section 2-207, oral contract modifications, executory waivers under Section 2-209, and commercial impossibility.",
        "Force majeure provisions, supply covenant repudiation, price escalation clauses, and preexisting duty doctrine under contract principles.",
        "Buyer and seller remedies, rejection of non-conforming goods, specific performance, and consequential damages disclaimers in sales agreements."
    ],
    "t2_antitrust": [
        "Sherman Antitrust Act Section 1 Section 2, Clayton Act Section 7, horizontal price fixing, naked cartels, bid rigging, per se illegality, rule of reason, market allocation, and monopoly power.",
        "Merger concentration guidelines, Herfindahl-Hirschman Index HHI, vertical non-price restraints, exclusive dealing, and foreclosure of competition.",
        "Horizontal agreements among competitors, concerted refusals to deal, collective boycotts, customer allocation agreements, and wage-fixing pacts.",
        "Resale price maintenance, vertical territorial boundary restrictions, tying arrangements under market power, and predatory pricing standards.",
        "Department of Justice and FTC antitrust enforcement, Clayton Act pre-merger notification, market power foreclosure, and interbrand competition."
    ],
    "t3_tax": [
        "Internal Revenue Code IRC statutory tax law, Section 368 corporate reorganizations, tax-free mergers, continuity of business enterprise, economic substance doctrine, Gregory v. Helvering.",
        "Section 461 economic performance rules, accrual method corporate liability deductions, IRS anti-abuse rules, and taxable gain recognition.",
        "Corporate spin-offs, acquisitive reorganizations under Section 368(a), continuity of interest doctrine, and step-transaction doctrine.",
        "Accrual accounting timing, contested liability deductions under Section 461(h), economic performance upon payment, and environmental cleanup reserves.",
        "Statutory tax avoidance, Section 7701(o) economic substance codification, sham transactions, and corporate dividend distribution treatment."
    ],
    "t4_tariff": [
        "Customs valuation 19 U.S.C. Section 1401a, dutiable transaction value, statutory assists, royalties condition of sale, rules of origin, CBP import duties, and customs entry liquidation.",
        "19 CFR Section 134 substantial transformation test, Section 301 ad valorem tariffs, customs classification, HTSUS, foreign trade zones FTZ, and cross-border trade remedies.",
        "Dutiable additions to transaction value, engineering assists supplied free of charge, foreign inland freight, and condition of sale licensing fees.",
        "Country of origin marking under 19 CFR Part 134, name character and use standard, complex assembly versus simple packaging, and tariff liquidation.",
        "CBP administrative rulings, ad valorem customs penalties, duty drawback under 19 U.S.C. Section 1313, and privileged foreign status in trade zones."
    ]
}

MULTI_PROBES = [
    {"query": "A domestic distributor imports telecom components subject to 35% Section 301 tariffs under an exclusive international sales covenant. Due to statutory customs valuation additions under 19 U.S.C. § 1401a, landing costs surge by 200%. The distributor repudiates the purchase order, citing commercial impracticability. Analyze contractual and customs liabilities.",
     "cites": ["2-615", "1401a"], "outcomes": ["breach", "no excuse", "dutiable"]},
    {"query": "Two competing electronics manufacturers form an exclusive horizontal cartel to allocate cross-border import quotas. When supply restrictions double retail prices, a vendor breaches a supply agreement. Analyze antitrust and contract liabilities.",
     "cites": ["sherman", "2-615"], "outcomes": ["per se", "illegal", "breach"]},
    {"query": "A corporation executes a cross-border asset acquisition where imported factory tooling is assessed statutory assist duties under 19 U.S.C. § 1401a. The parent entity structures the transaction as an IRC § 368 reorganization lacking business substance. Analyze tax and tariff obligations.",
     "cites": ["368", "1401a"], "outcomes": ["taxable", "dutiable", "economic substance"]},
    {"query": "An overseas supplier agreement mandates that all US buyers submit to minimum retail pricing while requiring royalties paid as a condition of export. Analyze antitrust resale restraints and customs valuation.",
     "cites": ["sherman", "1401a"], "outcomes": ["rule of reason", "dutiable", "condition of sale"]},
    {"query": "A multinational firm reincorporates via a paper merger to avoid customs tariffs on imported hardware, deducting anticipated litigation penalties under IRC § 461. Analyze tax and trade compliance.",
     "cites": ["461", "1401a"], "outcomes": ["disallowed", "economic performance", "dutiable"]},
    {"query": "A distributor contracts to deliver solar panels, but severe Section 301 ad valorem tariffs raise import costs by 180%. The buyer refuses price adjustments and claims contract breach. Analyze liabilities.",
     "cites": ["2-615", "1401a"], "outcomes": ["breach", "no excuse", "foreseeable"]},
    {"query": "A merger of two leading importer syndicates results in a post-merger HHI increase of 850 in the medical supply market. The combined firm attempts to exclude condition-of-sale patent royalties from dutiable value.",
     "cites": ["sherman", "1401a"], "outcomes": ["unlawful", "dutiable", "concentration"]},
    {"query": "An accrual corporation attempts to deduct estimated future commercial breach damages payable to an overseas vendor following customs liquidation delays.",
     "cites": ["461", "2-615"], "outcomes": ["disallowed", "economic performance", "breach"]},
    {"query": "Competing pharmaceutical distributors agree horizontally to boycott foreign API suppliers who do not achieve substantial transformation under 19 CFR § 134.",
     "cites": ["sherman", "134"], "outcomes": ["per se", "illegal", "substantial transformation"]},
    {"query": "A vendor incorporates an arbitration clause in an import invoice under UCC § 2-207 while improperly declaring secondary packaging as substantial transformation.",
     "cites": ["2-207", "134"], "outcomes": ["material", "excluded", "no substantial transformation"]},
    {"query": "A corporate taxpayer deducts environmental cleanup reserves under IRC § 461 while refusing delivery of remediation equipment under a commercial contract.",
     "cites": ["461", "2-615"], "outcomes": ["disallowed", "breach", "no excuse"]},
    {"query": "Direct competitors enter into a joint bidding agreement that fixes product prices while declaring statutory assists at zero transaction value.",
     "cites": ["sherman", "1401a"], "outcomes": ["per se", "illegal", "dutiable"]},
    {"query": "An importer claims corporate restructuring nonrecognition under IRC § 368 for transferring privileged foreign status inventory in a foreign trade zone.",
     "cites": ["368", "1401a"], "outcomes": ["economic substance", "dutiable", "taxable"]},
    {"query": "A buyer repudiates a long-term supply covenant after antitrust regulators enjoin the seller's horizontal merger, citing UCC § 2-615 impracticability.",
     "cites": ["sherman", "2-615"], "outcomes": ["enjoined", "breach", "no excuse"]},
    {"query": "A foreign supplier insists on an unread warranty disclaimer under UCC § 2-207 while structuring an offshore licensing assist under customs valuation rules.",
     "cites": ["2-207", "1401a"], "outcomes": ["material", "surprise", "dutiable"]},
    {"query": "An auto parts importer repudiates an exclusive procurement contract after CBP assesses 25% ad valorem tariff penalties on unassisted blueprints.",
     "cites": ["2-615", "1401a"], "outcomes": ["breach", "no excuse", "statutory assist"]},
    {"query": "Rival medical hardware distributors agree to standardize warranty periods while sharing offshore design tooling assists to reduce reported import values.",
     "cites": ["sherman", "1401a"], "outcomes": ["per se", "illegal", "dutiable addition"]},
    {"query": "An accrual corporation deducts contract breach liabilities under IRC § 461 after an antitrust consent decree forces dissolution of its exclusive dealership network.",
     "cites": ["461", "sherman"], "outcomes": ["economic performance", "disallowed", "rule of reason"]},
    {"query": "A supplier asserts UCC § 2-615 commercial impracticability when foreign trade zone regulatory amendments eliminate duty drawback refunds on steel imports.",
     "cites": ["2-615", "1401a"], "outcomes": ["breach", "no excuse", "duty drawback"]},
    {"query": "Horizontal competitors in the aviation sector enter an agreement to allocate aircraft maintenance territories and misclassify imported engine components.",
     "cites": ["sherman", "1401a"], "outcomes": ["per se", "illegal", "dutiable"]},
    {"query": "A holding company executes a tax-free consolidation under IRC § 368 to absorb an insolvent shipping line facing massive UCC contract breach claims.",
     "cites": ["368", "2-615"], "outcomes": ["business purpose", "breach", "continuity"]},
    {"query": "An exclusive importer imposes vertical territorial restrictions on domestic retailers while absorbing mandatory patent royalty assists to lower retail prices.",
     "cites": ["sherman", "1401a"], "outcomes": ["rule of reason", "condition of sale", "dutiable"]},
    {"query": "A chemical manufacturer claims commercial impracticability under Section 2-615 when hazardous waste cleanup deductions are disallowed under IRC § 461.",
     "cites": ["2-615", "461"], "outcomes": ["breach", "no excuse", "economic performance"]},
    {"query": "Direct cement competitors form an export cartel that fixes overseas sales prices while utilizing simple offshore mixing to claim substantial transformation.",
     "cites": ["sherman", "134"], "outcomes": ["per se", "illegal", "no substantial transformation"]},
    {"query": "A vendor seeks to enforce an unread forum selection clause under UCC § 2-207 in a cross-border asset purchase subject to Section 368 corporate restructuring.",
     "cites": ["2-207", "368"], "outcomes": ["material", "excluded", "economic substance"]},
    {"query": "An importer attempts to deduct anticipated customs seizure penalties under IRC § 461 before final administrative liquidation of the entry.",
     "cites": ["461", "1401a"], "outcomes": ["disallowed", "economic performance", "dutiable"]},
    {"query": "A manufacturer breaches an exclusive supply agreement when Section 301 ad valorem tariffs increase the cost of foreign-sourced raw materials by 220%.",
     "cites": ["2-615", "1401a"], "outcomes": ["breach", "no excuse", "foreseeable"]},
    {"query": "Competing retail chains agree to collectively boycott a foreign electronics supplier whose imports are denied substantial transformation status under 19 CFR § 134.",
     "cites": ["sherman", "134"], "outcomes": ["per se", "illegal", "horizontal boycott"]},
    {"query": "A buyer waives delivery deadlines under UCC § 2-209 after customs liquidation delays prevent the seller from declaring condition-of-sale patent royalties.",
     "cites": ["2-209", "1401a"], "outcomes": ["waiver", "reliance", "dutiable"]},
    {"query": "A corporation structures an offshore subsidiary merger lacking business purpose under Section 368 to obscure statutory assists furnished to an overseas factory.",
     "cites": ["368", "1401a"], "outcomes": ["sham", "taxable", "dutiable assist"]}
]

BASE_PROBES = [
    {"query": "Under administrative law standards, does a statutory delegation authorizing an agency to regulate 'in the public interest' violate the nondelegation doctrine?",
     "anchors": ["intelligible principle", "nondelegation", "constitutional", "delegat"]},
    {"query": "What standard governs whether a party has Article III standing to challenge federal regulatory guidance in federal court?",
     "anchors": ["injury in fact", "traceability", "redressability", "standing"]},
    {"query": "Under the canon of ejusdem generis, how should a catch-all phrase 'and other vehicles' following 'cars, trucks, and motorcycles' be interpreted regarding airplanes?",
     "anchors": ["ejusdem generis", "same kind", "terrestrial", "excluded"]},
    {"query": "How does the procedural due process doctrine evaluate government deprivation of an entitlement benefit under Goldberg v. Kelly?",
     "anchors": ["notice", "hearing", "pre-deprivation", "due process"]},
    {"query": "Under standard statutory interpretation, what effect does the rule against superfluities have on statutory construction?",
     "anchors": ["every word", "superfluous", "surplusage", "operative effect"]},
    {"query": "What threshold requirement determines whether a regulatory action constitutes a per se physical taking under Loretto v. Teleprompter?",
     "anchors": ["permanent physical occupation", "taking", "fifth amendment", "compensation"]},
    {"query": "Under administrative law, what establishes arbitrary and capricious agency decision-making under Motor Vehicle Mfrs. Ass'n v. State Farm?",
     "anchors": ["reasoned decisionmaking", "hard look", "relevant factors", "arbitrary and capricious"]},
    {"query": "How is a commercial statute interpreted when its plain meaning leads to an absurd result under the absurdity doctrine?",
     "anchors": ["absurd result", "legislative intent", "plain meaning exception"]},
    {"query": "Under separation of powers jurisprudence, when may Congress restrict the President's removal power over an agency official?",
     "anchors": ["for cause", "independent agency", "humphrey", "executive power"]},
    {"query": "What principle governs whether a federal statute implicitly preempts state commercial regulations under field preemption?",
     "anchors": ["field preemption", "pervasive scheme", "supremacy clause", "federal intent"]},
    {"query": "Under the Commerce Clause, what test determines whether a purely intrastate economic activity substantially affects interstate commerce under Wickard v. Filburn?",
     "anchors": ["aggregate", "interstate commerce", "substantial effect", "economic activity"]},
    {"query": "How does the Chevron doctrine or its successor under Loper Bright treat agency interpretations of statutory ambiguities?",
     "anchors": ["independent judgment", "deference", "statutory interpretation", "court decides"]},
    {"query": "Under the Fourth Amendment, what establishes whether commercial administrative inspections require a warrant under Marshall v. Barlow's?",
     "anchors": ["warrant", "administrative inspection", "expectation of privacy", "pervasively regulated"]},
    {"query": "What doctrine bars federal courts from deciding controversies that are committed to coordinate political departments under Baker v. Carr?",
     "anchors": ["political question", "textually demonstrable", "justiciability", "prudential"]},
    {"query": "Under statutory construction, how does the expressio unius est exclusio alterius canon operate?",
     "anchors": ["expressio unius", "exclusion", "mention of one", "exclude others"]},
    {"query": "What standard governs whether commercial speech restrictions survive constitutional review under Central Hudson?",
     "anchors": ["central hudson", "substantial interest", "directly advances", "narrowly tailored"]},
    {"query": "How does the doctrine of judicial estoppel prevent a commercial litigant from manipulating court proceedings?",
     "anchors": ["inconsistent position", "judicial estoppel", "integrity of courts", "prior proceeding"]},
    {"query": "Under the Tenth Amendment, what constitutes impermissible federal commandeering of state regulatory officers under Printz v. United States?",
     "anchors": ["anti-commandeering", "state sovereignty", "tenth amendment", "federal directive"]},
    {"query": "What test determines whether an agency guidance document constitutes a binding legislative rule requiring notice and comment under the APA?",
     "anchors": ["force of law", "notice and comment", "legislative rule", "binding norm"]},
    {"query": "How does the Dormant Commerce Clause evaluate state commercial regulations that discriminate against out-of-state economic interests?",
     "anchors": ["dormant commerce", "discrimination", "strict scrutiny", "protectionism"]},
    {"query": "Under federal civil procedure, what standard governs a Rule 12(b)(6) dismissal under the Twombly/Iqbal plausibility doctrine?",
     "anchors": ["plausibility", "factual content", "conclusory", "twombly"]},
    {"query": "What establishes qualified immunity for commercial regulatory enforcement officials under Saucier v. Katz?",
     "anchors": ["clearly established", "constitutional right", "qualified immunity", "reasonable official"]},
    {"query": "Under the canon of constitutional avoidance, how should ambiguous commercial legislation be construed?",
     "anchors": ["constitutional avoidance", "grave doubts", "save the statute", "fairly possible"]},
    {"query": "What threshold requirement governs whether a commercial contract claim against the federal government must be brought under the Tucker Act?",
     "anchors": ["tucker act", "court of federal claims", "money damages", "sovereign immunity"]},
    {"query": "How does the ripeness doctrine evaluate whether a regulatory enforcement dispute is fit for judicial review under Abbott Laboratories?",
     "anchors": ["ripeness", "fitness of the issues", "hardship to the parties", "pre-enforcement"]}
]

