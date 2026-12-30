// NGAY 9 - Kiem rieng gap (vet can moi cap a, b thuoc -127..127) va argmax (co diem toan am, co diem bang nhau)
`timescale 1ns/1ps
module tb_gap_argmax;
  reg clk = 0, rst = 1, gv = 0, av = 0;
  always #5 clk = ~clk;
  reg signed [7:0] gx = 0;    wire gov;  wire signed [8:0] god;
  reg signed [31:0] ax = 0;   wire adone; wire [1:0] alop;
  integer a, b, loi_g, loi_a, m, j, dap;
  reg signed [31:0] s [0:3];
  integer hat;

  gap    u_gap (.clk(clk), .rst(rst), .in_valid(gv), .in_data(gx), .out_valid(gov), .out_data(god));
  argmax u_arg (.clk(clk), .rst(rst), .in_valid(av), .in_data(ax), .done(adone), .lop(alop));

  initial begin
    loi_g = 0; loi_a = 0; hat = 9;
    repeat (2) @(negedge clk);
    rst = 0; gv = 1;
    for (a = -127; a <= 127; a = a + 1)
      for (b = -127; b <= 127; b = b + 1) begin
        gx = a; @(negedge clk);
        gx = b; @(negedge clk);
        if (!gov || god !== a + b) loi_g = loi_g + 1;
      end
    gv = 0;
    for (m = 0; m < 1000; m = m + 1) begin
      for (j = 0; j < 4; j = j + 1) begin
        if (m < 500) s[j] = -1 - ($random(hat) & 1023);        // toan so am
        else         s[j] = ($random(hat) & 7) - 4;            // hay bi bang nhau
      end
      dap = 0;
      for (j = 1; j < 4; j = j + 1) if (s[j] > s[dap]) dap = j;
      av = 1;
      for (j = 0; j < 4; j = j + 1) begin ax = s[j]; @(negedge clk); end
      av = 0;
      if (!adone || alop !== dap) loi_a = loi_a + 1;
    end
    $display("gap   : %0d cap, %0d lech", 255*255, loi_g);
    $display("argmax: 1000 bo, %0d lech", loi_a);
    if (loi_g + loi_a == 0) $display("PASS"); else $display("FAIL");
    $stop;
  end
endmodule
