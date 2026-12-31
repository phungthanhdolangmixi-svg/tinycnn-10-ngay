// NGAY 9 - Kiem rieng gap (toan 127, toan -127, ngau nhien co dau) va argmax (toan am, bang nhau)
`timescale 1ns/1ps
module tb_gap_argmax;
  reg clk = 0, rst = 1, gv = 0, av = 0;
  always #5 clk = ~clk;
  reg signed [7:0] gx = 0;    wire gov;   wire signed [11:0] god;
  reg signed [31:0] ax = 0;   wire adone; wire [1:0] alop;
  integer loi_g, loi_a, m, j, dap, tong;
  reg signed [31:0] s [0:1];
  integer hat;

  gap #(.N(10))   u_gap (.clk(clk), .rst(rst), .in_valid(gv), .in_data(gx), .out_valid(gov), .out_data(god));
  argmax #(.C(2)) u_arg (.clk(clk), .rst(rst), .in_valid(av), .in_data(ax), .done(adone), .lop(alop));

  initial begin
    loi_g = 0; loi_a = 0; hat = 9;
    repeat (2) @(negedge clk);
    rst = 0; gv = 1;
    for (m = 0; m < 5000; m = m + 1) begin
      tong = 0;
      for (j = 0; j < 10; j = j + 1) begin
        if (m == 0)      gx = 127;                             // tong lon nhat  1270
        else if (m == 1) gx = -127;                            // tong nho nhat -1270
        else begin gx = $random(hat); if (gx == -128) gx = -127; end
        tong = tong + gx;
        @(negedge clk);
      end
      if (!gov || god !== tong) loi_g = loi_g + 1;
    end
    gv = 0;
    for (m = 0; m < 2000; m = m + 1) begin
      for (j = 0; j < 2; j = j + 1) begin
        if (m < 1000) s[j] = -1 - ($random(hat) & 1023);       // toan so am
        else          s[j] = ($random(hat) & 7) - 4;           // hay bi bang nhau
      end
      dap = (s[1] > s[0]) ? 1 : 0;                             // bang nhau thi giu lop 0, giong np.argmax
      av = 1;
      for (j = 0; j < 2; j = j + 1) begin ax = s[j]; @(negedge clk); end
      av = 0;
      if (!adone || alop !== dap) loi_a = loi_a + 1;
    end
    $display("gap   : 5000 kenh, %0d lech", loi_g);
    $display("argmax: 2000 cap, %0d lech", loi_a);
    if (loi_g + loi_a == 0) $display("PASS"); else $display("FAIL");
    $stop;
  end
endmodule
