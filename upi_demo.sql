BEGIN TRANSACTION;
CREATE TABLE transactions (
    txn_id TEXT PRIMARY KEY,
    user_id TEXT,
    counterparty TEXT,
    txn_type TEXT,
    amount REAL,
    mode_of_payment TEXT,
    status TEXT,
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);
INSERT INTO "transactions" VALUES('T001','U001','Neha','DEBIT',1200.0,'UPI','SUCCESS');
INSERT INTO "transactions" VALUES('T002','U001','Rohan','DEBIT',2500.0,'CARD','SUCCESS');
INSERT INTO "transactions" VALUES('T003','U001','Priya','CREDIT',3000.0,'UPI','PENDING');
INSERT INTO "transactions" VALUES('T004','U001','Kunal','DEBIT',800.0,'AUTOPAY','SUCCESS');
INSERT INTO "transactions" VALUES('T005','U002','Aarav','CREDIT',1200.0,'UPI','SUCCESS');
INSERT INTO "transactions" VALUES('T006','U002','Priya','DEBIT',1500.0,'UPI','SUCCESS');
INSERT INTO "transactions" VALUES('T007','U002','Kunal','DEBIT',700.0,'CASH','SUCCESS');
INSERT INTO "transactions" VALUES('T008','U002','Aarav','DEBIT',500.0,'AUTOPAY','PENDING');
INSERT INTO "transactions" VALUES('T009','U003','Aarav','CREDIT',2500.0,'CARD','SUCCESS');
INSERT INTO "transactions" VALUES('T010','U003','Priya','DEBIT',1800.0,'UPI','SUCCESS');
INSERT INTO "transactions" VALUES('T011','U003','Kunal','DEBIT',900.0,'UPI','SUCCESS');
INSERT INTO "transactions" VALUES('T012','U003','Neha','CREDIT',400.0,'UPI','PENDING');
INSERT INTO "transactions" VALUES('T013','U004','Aarav','DEBIT',3000.0,'AUTOPAY','SUCCESS');
INSERT INTO "transactions" VALUES('T014','U004','Rohan','CREDIT',1800.0,'UPI','SUCCESS');
INSERT INTO "transactions" VALUES('T015','U004','Kunal','DEBIT',2200.0,'CARD','SUCCESS');
INSERT INTO "transactions" VALUES('T016','U004','Neha','DEBIT',1200.0,'UPI','PENDING');
INSERT INTO "transactions" VALUES('T017','U005','Aarav','DEBIT',600.0,'UPI','SUCCESS');
INSERT INTO "transactions" VALUES('T018','U005','Priya','CREDIT',900.0,'UPI','SUCCESS');
INSERT INTO "transactions" VALUES('T019','U005','Neha','DEBIT',1100.0,'CARD','SUCCESS');
INSERT INTO "transactions" VALUES('T020','U005','Rohan','DEBIT',750.0,'UPI','PENDING');
CREATE TABLE users (
    user_id TEXT PRIMARY KEY,
    user_name TEXT,
    autopay_enabled BOOLEAN,
    autopay_limit REAL
);
INSERT INTO "users" VALUES('U001','Aarav',1,5000.0);
INSERT INTO "users" VALUES('U002','Neha',1,3000.0);
INSERT INTO "users" VALUES('U003','Rohan',0,0.0);
INSERT INTO "users" VALUES('U004','Priya',1,10000.0);
INSERT INTO "users" VALUES('U005','Kunal',0,0.0);
COMMIT;
