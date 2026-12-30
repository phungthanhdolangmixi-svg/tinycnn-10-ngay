// NGAY 8 - Requant: 32 bit -> 8 bit bang nhan M0, cong nua, dich phai SH, kep. Mach to hop.
module requant #(
  parameter [15:0] M0 = 16'd1,
  parameter        SH = 1
)(
  input  wire signed [31:0] a,
  output wire signed [7:0]  q
);
  wire signed [48:0] tich = a * $signed({1'b0, M0});
  wire signed [48:0] dich = (tich + (49'sd1 <<< (SH - 1))) >>> SH;
  assign q = (dich >  127) ?  8'sd127 :
             (dich < -127) ? -8'sd127 : dich[7:0];
endmodule
